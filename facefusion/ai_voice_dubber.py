import argparse
import asyncio
import ctypes
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

for _stream in (sys.stdout, sys.stderr):
	if _stream is not None and hasattr(_stream, 'reconfigure'):
		try:
			_stream.reconfigure(encoding='utf-8', errors='replace')
		except Exception:
			pass

BASE_DIR = Path(__file__).resolve().parent


def emit_progress(pct: int, label: str) -> None:
	pct_clamped = max(0, min(100, int(pct)))
	print(f'PROGRESS: {pct_clamped} | {label}', flush=True)


def fmt_mmss(seconds: float) -> str:
	sec = max(0, int(round(seconds)))
	return f'{sec // 60:02d}:{sec % 60:02d}'


def get_physical_cpu_cores() -> int:
	if sys.platform.startswith('win'):
		try:
			class _SLPI(ctypes.Structure):
				_fields_ = [
					('ProcessorMask', ctypes.c_size_t),
					('Relationship', ctypes.c_int),
					('Reserved', ctypes.c_ulonglong * 2),
				]

			kernel32 = ctypes.windll.kernel32
			buf_len = ctypes.c_ulong(0)
			kernel32.GetLogicalProcessorInformation(None, ctypes.byref(buf_len))
			if buf_len.value > 0:
				cnt = buf_len.value // ctypes.sizeof(_SLPI)
				arr = (_SLPI * cnt)()
				if kernel32.GetLogicalProcessorInformation(arr, ctypes.byref(buf_len)):
					phys = sum(1 for item in arr if item.Relationship == 0)
					if phys >= 1:
						return min(phys, 8)
		except Exception:
			pass
	logical = os.cpu_count() or 2
	return max(1, min(logical // 2 if logical >= 4 else logical, 8))


def setup_environment() -> None:
	path_entries: List[str] = []
	for d in (BASE_DIR / 'runtime', BASE_DIR / 'bin'):
		if d.is_dir():
			path_entries.append(str(d))
	nv_root = BASE_DIR / '.venv' / 'Lib' / 'site-packages' / 'nvidia'
	if nv_root.is_dir():
		for pkg in nv_root.iterdir():
			b = pkg / 'bin'
			if b.is_dir():
				path_entries.append(str(b))
	if path_entries:
		os.environ['PATH'] = os.pathsep.join(path_entries) + os.pathsep + os.environ.get('PATH', '')
	os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'


setup_environment()

import aiohttp
import edge_tts
import faster_whisper
import numpy as np

# Silence verbose missing-phoneme warnings from piper_tts
logging.getLogger('piper').setLevel(logging.ERROR)
logging.getLogger('piper_tts').setLevel(logging.ERROR)

# Force IPv4 for aiohttp to avoid 10s+ IPv6 DNS/connection stalls on Windows ISPs
_orig_tcp_connector_init = aiohttp.TCPConnector.__init__


def _ipv4_tcp_connector_init(self, *args, **kwargs):
	kwargs.setdefault('family', socket.AF_INET)
	return _orig_tcp_connector_init(self, *args, **kwargs)


aiohttp.TCPConnector.__init__ = _ipv4_tcp_connector_init

EDGE_VOICE_MAP = {
	'ai_vi_hoaimy': 'vi-VN-HoaiMyNeural',
	'ai_vi_namminh': 'vi-VN-NamMinhNeural',
}

VIENEU_ONNX_DIR = BASE_DIR / '.assets' / 'models' / 'vieneu_v3turbo' / 'onnx_update'

SAMPLE_RATE = 44100


def get_ffmpeg() -> str:
	local = BASE_DIR / 'bin' / 'ffmpeg.exe'
	if local.is_file():
		return str(local)
	found = shutil.which('ffmpeg')
	if not found:
		raise RuntimeError('Không tìm thấy ffmpeg.exe')
	return found


def get_ffprobe() -> str:
	local = BASE_DIR / 'bin' / 'ffprobe.exe'
	if local.is_file():
		return str(local)
	found = shutil.which('ffprobe')
	if not found:
		raise RuntimeError('Không tìm thấy ffprobe.exe')
	return found


def get_media_duration(media_path: str) -> float:
	ffprobe = get_ffprobe()
	out = subprocess.check_output(
		[
			ffprobe,
			'-v',
			'error',
			'-show_entries',
			'format=duration',
			'-of',
			'default=noprint_wrappers=1:nokey=1',
			media_path,
		],
		text=True,
		creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
	).strip()
	return float(out)


def extract_pcm_16k(media_path: str, max_duration: Optional[float] = None) -> np.ndarray:
	ffmpeg = get_ffmpeg()
	cmd = [ffmpeg, '-v', 'error']
	if max_duration and max_duration > 0:
		cmd.extend(['-t', f'{max_duration:.3f}'])
	cmd.extend(['-i', media_path, '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])
	raw = subprocess.check_output(cmd, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
	return np.frombuffer(raw, dtype=np.float32)


def load_whisper_model() -> Tuple[faster_whisper.WhisperModel, str]:
	model_dir = BASE_DIR / '.assets' / 'models' / 'whisper-small'
	if not model_dir.is_dir():
		model_dir.parent.mkdir(parents=True, exist_ok=True)
		faster_whisper.download_model('small', output_dir=str(model_dir))
	try:
		return faster_whisper.WhisperModel(str(model_dir), device='cuda', compute_type='float16'), 'cuda'
	except Exception:
		threads = get_physical_cpu_cores()
		return faster_whisper.WhisperModel(str(model_dir), device='cpu', compute_type='int8', cpu_threads=threads), 'cpu'


TEXT_CHAR_RE = re.compile(r'[\wÀ-ỹ\u0e00-\u19ff\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]')
CLAUSE_PUNCT = (',', '.', '!', '?', ';', ':', '，', '。', '！', '？', '；', '、')


def _split_long_segment(start: float, end: float, text: str) -> List[Tuple[float, float, str]]:
	clean = re.sub(r'\s+', ' ', text).strip()
	if not clean or not TEXT_CHAR_RE.search(clean):
		return []
	dur = max(0.25, end - start)
	if dur <= 5.8 and len(clean) <= 110:
		return [(max(0.0, start), max(end, start + 0.25), clean)]

	clauses = [c.strip() for c in re.split(r'(?<=[.,!?;:，。！？；、])\s*', clean) if c.strip()]
	if len(clauses) <= 1:
		if ' ' in clean:
			words = clean.split(' ')
			mid = max(1, len(words) // 2)
			clauses = [' '.join(words[:mid]).strip(), ' '.join(words[mid:]).strip()]
		else:
			mid = max(1, len(clean) // 2)
			clauses = [clean[:mid].strip(), clean[mid:].strip()]
		clauses = [c for c in clauses if c]

	merged: List[str] = []
	for c in clauses:
		sep = ' ' if (' ' in clean) else ''
		if merged and len(merged[-1]) + len(sep) + len(c) <= 72:
			merged[-1] = f'{merged[-1]}{sep}{c}'
		else:
			merged.append(c)

	total_chars = max(sum(len(c) for c in merged), 1)
	cur_t = max(0.0, start)
	out: List[Tuple[float, float, str]] = []
	for idx, c in enumerate(merged):
		share = dur * (len(c) / total_chars)
		en_t = end if idx == len(merged) - 1 else min(cur_t + share, end)
		if TEXT_CHAR_RE.search(c):
			out.append((cur_t, max(en_t, cur_t + 0.25), c))
		cur_t = en_t
	return out


def translate_text(text: str, target_lang: str, source_lang: str = 'auto') -> str:
	if not text or not text.strip() or not target_lang or target_lang == 'none':
		return text
	import requests

	sl = 'auto' if not source_lang or source_lang == 'auto' else source_lang
	url = 'https://translate.googleapis.com/translate_a/single'
	params = {
		'client': 'gtx',
		'sl': sl,
		'tl': target_lang,
		'dt': 't',
		'q': text,
	}
	for attempt in range(3):
		try:
			resp = requests.get(url, params=params, timeout=12)
			if resp.status_code == 200:
				data = resp.json()
				if isinstance(data, list) and data and isinstance(data[0], list):
					translated = ''.join(seg[0] for seg in data[0] if isinstance(seg, list) and seg and seg[0])
					if translated.strip():
						return translated.strip()
		except Exception:
			pass
	return text


def translate_phrases(
	phrases: List[Tuple[float, float, str]],
	target_lang: str,
	source_lang: str = 'auto',
	progress_range: Optional[Tuple[int, int]] = None,
) -> List[Tuple[float, float, str]]:
	if not phrases or not target_lang or target_lang == 'none':
		return phrases
	if source_lang and source_lang != 'auto' and source_lang == target_lang:
		return phrases

	print(f'Đang dịch {len(phrases)} câu sang ngôn ngữ "{target_lang}"...', flush=True)
	result: List[Tuple[float, float, str]] = []
	total = max(1, len(phrases))
	for idx, (st, en, tx) in enumerate(phrases):
		tr = translate_text(tx, target_lang=target_lang, source_lang=source_lang)
		result.append((st, en, tr))
		if progress_range is not None:
			ps, pe = progress_range
			pct = ps + int((pe - ps) * ((idx + 1) / total))
			emit_progress(pct, f'Đang dịch lời thoại ({idx + 1}/{len(phrases)} câu)...')
	return result


GOOGLE_STT_LANG_MAP = {
	'km': 'km-KH',
	'lo': 'lo-LA',
	'my': 'my-MM',
	'th': 'th-TH',
	'vi': 'vi-VN',
	'zh': 'zh-CN',
	'en': 'en-US',
	'ja': 'ja-JP',
	'ko': 'ko-KR',
	'fr': 'fr-FR',
}


def transcribe_with_vad_google_stt(
	audio_16k: np.ndarray,
	lang_code: str,
	progress_range: Tuple[int, int] = (5, 95),
) -> List[Tuple[float, float, str]]:
	import speech_recognition as sr
	from faster_whisper.vad import VadOptions, get_speech_timestamps

	p_start, p_end = progress_range
	google_lang = GOOGLE_STT_LANG_MAP.get(lang_code, 'km-KH')
	print(f'Dùng bộ nhận diện chuyên dụng Google STT ({google_lang}) cho ngôn ngữ "{lang_code}"...', flush=True)

	vad_opts = VadOptions(min_silence_duration_ms=300, min_speech_duration_ms=250)
	raw_ts = get_speech_timestamps(audio_16k, vad_options=vad_opts, sampling_rate=16000)
	if not raw_ts:
		total_s = audio_16k.size / 16000.0
		raw_ts = [{'start': 0, 'end': audio_16k.size}] if total_s > 0.2 else []

	chunks: List[Tuple[int, int]] = []
	for seg in raw_ts:
		s_i, e_i = int(seg['start']), int(seg['end'])
		if chunks and (s_i - chunks[-1][1]) < int(0.32 * 16000) and (e_i - chunks[-1][0]) <= int(8.5 * 16000):
			chunks[-1] = (chunks[-1][0], e_i)
		else:
			max_len = int(9.0 * 16000)
			cur = s_i
			while cur < e_i:
				nxt = min(e_i, cur + max_len)
				chunks.append((cur, nxt))
				cur = nxt

	recognizer = sr.Recognizer()
	phrases: List[Tuple[float, float, str]] = []
	total_chunks = max(1, len(chunks))
	for idx, (s_i, e_i) in enumerate(chunks):
		seg_audio = audio_16k[s_i:e_i]
		if seg_audio.size < 3200:
			continue
		pcm16 = (np.clip(seg_audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
		ad = sr.AudioData(pcm16, 16000, 2)
		try:
			text = recognizer.recognize_google(ad, language=google_lang)
			text = (text or '').strip()
			if text:
				phrases.append((s_i / 16000.0, e_i / 16000.0, text))
		except Exception:
			pass
		pct = p_start + int((p_end - p_start) * ((idx + 1) / total_chunks))
		emit_progress(pct, f'Đang nhận diện Google STT ({idx + 1}/{len(chunks)} đoạn)...')
	return phrases


def transcribe_phrases(
	media_path: str,
	max_duration: Optional[float] = None,
	source_lang: str = 'auto',
	translate_to: str = 'none',
	progress_range: Tuple[int, int] = (0, 100),
) -> List[Tuple[float, float, str]]:
	p_start, p_end = progress_range
	need_translate = bool(translate_to and translate_to != 'none' and source_lang != translate_to)
	stt_end = p_start + int((p_end - p_start) * (0.85 if need_translate else 1.0))

	emit_progress(p_start, 'Đang trích xuất âm thanh từ video gốc...')
	audio_16k = extract_pcm_16k(media_path, max_duration=max_duration)
	if audio_16k.size < 1600:
		return []
	audio_dur = max(0.5, audio_16k.size / 16000.0)

	# Khmer, Lao, Myanmar: whisper-small hallucinates/repeats heavily -> use Silero VAD + Google STT directly
	if source_lang in ('km', 'lo', 'my'):
		phrases = transcribe_with_vad_google_stt(audio_16k, source_lang, progress_range=(p_start + 2, stt_end))
		if translate_to and translate_to != 'none' and source_lang != translate_to:
			phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=source_lang, progress_range=(stt_end, p_end))
		emit_progress(p_end, f'Đã nhận diện xong {len(phrases)} câu thoại.')
		return phrases

	emit_progress(p_start + max(1, int((stt_end - p_start) * 0.04)), 'Đang nạp mô hình nhận diện giọng nói AI...')
	model, device = load_whisper_model()
	is_cuda = device == 'cuda'
	lang_arg = None if (not source_lang or source_lang == 'auto') else source_lang
	print(
		f'Bắt đầu nhận diện lời nói ({fmt_mmss(audio_dur)}) bằng {"GPU CUDA" if is_cuda else f"CPU ({get_physical_cpu_cores()} nhân)"}...',
		flush=True,
	)

	segments, info = model.transcribe(
		audio_16k,
		language=lang_arg,
		beam_size=5 if is_cuda else 1,
		word_timestamps=is_cuda,
		condition_on_previous_text=False,
		vad_filter=True,
		vad_parameters={'min_silence_duration_ms': 250},
	)
	detected_lang = getattr(info, 'language', None) or source_lang
	print(f'Ngôn ngữ phát hiện trong video: {detected_lang}', flush=True)

	# If auto-detected Khmer/Lao/Myanmar, switch immediately to Google STT for accurate transcription
	if detected_lang in ('km', 'lo', 'my'):
		del model
		phrases = transcribe_with_vad_google_stt(audio_16k, detected_lang, progress_range=(p_start + 5, stt_end))
		if translate_to and translate_to != 'none' and detected_lang != translate_to:
			phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=detected_lang, progress_range=(stt_end, p_end))
		emit_progress(p_end, f'Đã nhận diện xong {len(phrases)} câu thoại.')
		return phrases

	phrases: List[Tuple[float, float, str]] = []
	last_pct = p_start
	seg_count = 0

	if is_cuda:
		words = []
		for seg in segments:
			seg_count += 1
			for w in (seg.words or []):
				if w.word and w.word.strip():
					words.append(w)
			frac = min(1.0, max(0.0, float(seg.end) / audio_dur))
			pct = p_start + int((stt_end - p_start) * (0.05 + 0.95 * frac))
			if pct > last_pct or seg_count <= 2:
				last_pct = pct
				emit_progress(pct, f'Đang nhận diện lời nói ({fmt_mmss(float(seg.end))} / {fmt_mmss(audio_dur)})...')
		if words:
			cur = []
			for w in words:
				if cur:
					gap = w.start - cur[-1].end
					prev_punct = cur[-1].word.strip().endswith(CLAUSE_PUNCT)
					cur_len = w.end - cur[0].start
					if (gap >= 0.38 and cur_len >= 1.1) or gap >= 0.65 or (prev_punct and cur_len >= 2.2) or cur_len >= 5.2:
						text = ''.join(x.word for x in cur).strip()
						if text and TEXT_CHAR_RE.search(text):
							phrases.append((max(0.0, float(cur[0].start)), float(cur[-1].end), text))
						cur = []
				cur.append(w)
			if cur:
				text = ''.join(x.word for x in cur).strip()
				if text and TEXT_CHAR_RE.search(text):
					phrases.append((max(0.0, float(cur[0].start)), float(cur[-1].end), text))
	else:
		for seg in segments:
			seg_count += 1
			seg_text = (seg.text or '').strip()
			if seg_text:
				phrases.extend(_split_long_segment(float(seg.start), float(seg.end), seg_text))
			frac = min(1.0, max(0.0, float(seg.end) / audio_dur))
			pct = p_start + int((stt_end - p_start) * (0.05 + 0.95 * frac))
			if pct > last_pct or seg_count <= 3 or seg_count % 5 == 0:
				last_pct = pct
				emit_progress(pct, f'Đang nhận diện lời nói ({fmt_mmss(float(seg.end))} / {fmt_mmss(audio_dur)})...')
			if seg_text and (seg_count <= 3 or seg_count % 6 == 0):
				preview = seg_text if len(seg_text) <= 75 else (seg_text[:72] + '...')
				print(f'  [{fmt_mmss(float(seg.start))}] {preview}', flush=True)

	del model
	if translate_to and translate_to != 'none' and detected_lang != translate_to:
		phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=detected_lang or 'auto', progress_range=(stt_end, p_end))
	emit_progress(p_end, f'Đã nhận diện xong {len(phrases)} câu thoại.')
	return phrases


def format_phrases_text(phrases: List[Tuple[float, float, str]]) -> str:
	return '\n'.join(f'[{st:.2f} - {en:.2f}] {tx}' for st, en, tx in phrases)


def parse_custom_script(script_text: str, total_dur: float, fallback_media: Optional[str] = None) -> List[Tuple[float, float, str]]:
	lines = [ln.lstrip('\ufeff').strip() for ln in script_text.lstrip('\ufeff').splitlines() if ln.lstrip('\ufeff').strip()]
	if not lines:
		return []

	timed_pattern = re.compile(r'^\[?\s*(\d+(?:\.\d+)?)\s*(?:s)?\s*[-–>to]+\s*(\d+(?:\.\d+)?)\s*(?:s)?\s*\]?\s*[:\-]?\s*(.+)$')
	timed_phrases: List[Tuple[float, float, str]] = []
	plain_lines: List[str] = []

	for ln in lines:
		m = timed_pattern.match(ln)
		if m:
			st = float(m.group(1))
			en = float(m.group(2))
			tx = m.group(3).strip()
			if tx and st < total_dur:
				en = min(max(en, st + 0.3), total_dur)
				timed_phrases.append((st, en, tx))
		else:
			plain_lines.append(ln)

	if timed_phrases:
		return timed_phrases

	full_text = ' '.join(plain_lines).strip()
	if not full_text:
		return []

	clauses = [c.strip() for c in re.split(r'(?<=[.,!?;])\s+|\n+', full_text) if c.strip()]
	if not clauses:
		clauses = [full_text]

	speech_start = 0.2
	speech_end = max(total_dur - 0.2, 0.8)
	if fallback_media:
		detected = transcribe_phrases(fallback_media, max_duration=total_dur)
		if detected:
			speech_start = detected[0][0]
			speech_end = min(detected[-1][1], total_dur)
			if len(clauses) == len(detected):
				return [(detected[i][0], detected[i][1], clauses[i]) for i in range(len(clauses))]

	span = max(speech_end - speech_start, 0.5)
	total_chars = max(sum(len(c) for c in clauses), 1)
	cur_t = speech_start
	result: List[Tuple[float, float, str]] = []
	for idx, c in enumerate(clauses):
		share = span * (len(c) / total_chars)
		end_t = speech_end if idx == len(clauses) - 1 else min(cur_t + share, speech_end)
		result.append((cur_t, max(end_t - 0.08, cur_t + 0.25), c))
		cur_t = end_t
	return result


def _norm_alnum(text: str) -> str:
	return ''.join(ch.lower() for ch in text if ch.isalnum())


def _slice_batched_edge_mp3(
	batch_items: List[Tuple[int, str]],
	audio_bytes: bytes,
	metas: List[dict],
	out_dir: Path,
) -> Dict[int, Path]:
	"""Slice a 48kbps CBR 24kHz mono Edge-TTS MP3 stream into per-phrase MP3 files using SentenceBoundary ticks."""
	frame_bytes = 144  # 576 samples @ 24kHz = 0.024s * 6000 bytes/s = 144 bytes/frame
	ticks_per_frame = 240_000  # 0.024s * 10,000,000 ticks/s
	total_frames = len(audio_bytes) // frame_bytes
	if total_frames < 2 or not metas:
		return {}

	matched_spans: List[Tuple[int, int, int]] = []  # (phrase_idx, start_ticks, end_ticks)
	m_ptr = 0
	for p_idx, p_text in batch_items:
		target_len = len(_norm_alnum(p_text))
		if target_len == 0 or m_ptr >= len(metas):
			continue
		st_ticks = int(metas[m_ptr]['offset'])
		en_ticks = int(metas[m_ptr]['offset'] + metas[m_ptr]['duration'])
		acc_len = len(_norm_alnum(metas[m_ptr].get('text', '')))
		m_ptr += 1

		while acc_len < target_len and m_ptr < len(metas):
			nxt_len = len(_norm_alnum(metas[m_ptr].get('text', '')))
			if abs((acc_len + nxt_len) - target_len) <= abs(target_len - acc_len):
				en_ticks = int(metas[m_ptr]['offset'] + metas[m_ptr]['duration'])
				acc_len += nxt_len
				m_ptr += 1
			else:
				break
		matched_spans.append((p_idx, st_ticks, en_ticks))

	written: Dict[int, Path] = {}
	for k, (p_idx, st_ticks, _en_ticks) in enumerate(matched_spans):
		f_start = max(0, min(total_frames - 1, st_ticks // ticks_per_frame))
		if k + 1 < len(matched_spans):
			nxt_st_ticks = matched_spans[k + 1][1]
			f_end = max(f_start + 1, min(total_frames, nxt_st_ticks // ticks_per_frame))
		else:
			f_end = total_frames
		chunk = audio_bytes[f_start * frame_bytes : f_end * frame_bytes]
		if len(chunk) >= frame_bytes * 2:
			out_mp3 = out_dir / f'seg_{p_idx:04d}.mp3'
			out_mp3.write_bytes(chunk)
			written[p_idx] = out_mp3
	return written


async def synthesize_edge_online(
	phrases: List[Tuple[float, float, str]],
	voice_name: str,
	out_dir: Path,
	progress_range: Tuple[int, int] = (65, 88),
) -> Tuple[List[Optional[Path]], List[int]]:
	"""Synthesize phrases via Edge-TTS in ~2.5KB batches (3-5 requests per 6-min video instead of 120+)
	to avoid Microsoft WebSocket rate-limiting (close code 1006). Returns (paths, failed_indices)."""
	total = max(1, len(phrases))
	p_start, p_end = progress_range
	results: List[Optional[Path]] = [None] * len(phrases)

	valid_items: List[Tuple[int, str]] = []
	for i, (_, _, text) in enumerate(phrases):
		clean = re.sub(r'\s+', ' ', text).strip()
		if not clean or not re.search(r'[\wÀ-ỹ]', clean):
			continue
		if clean[-1] not in '.!?…':
			clean_for_batch = clean + '.'
		else:
			clean_for_batch = clean
		valid_items.append((i, clean_for_batch))

	if not valid_items:
		return results, []

	# Group into ~2500-byte batches (max 30 phrases/batch) so a 123-phrase video needs only ~4 connections
	batches: List[List[Tuple[int, str]]] = []
	cur_batch: List[Tuple[int, str]] = []
	cur_bytes = 0
	for item in valid_items:
		b_len = len(item[1].encode('utf-8')) + 2
		if cur_batch and (cur_bytes + b_len > 2500 or len(cur_batch) >= 30):
			batches.append(cur_batch)
			cur_batch = []
			cur_bytes = 0
		cur_batch.append(item)
		cur_bytes += b_len
	if cur_batch:
		batches.append(cur_batch)

	completed = 0
	failed_indices: List[int] = []
	rate_limited_hard = False

	connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=2, keepalive_timeout=25.0)
	try:
		for b_idx, batch in enumerate(batches):
			if rate_limited_hard:
				failed_indices.extend(idx for idx, _ in batch)
				continue

			if b_idx > 0:
				await asyncio.sleep(1.2)

			joined_text = '\n'.join(tx for _, tx in batch)
			audio_buf = bytearray()
			metas: List[dict] = []
			batch_ok = False

			for attempt in range(2):
				audio_buf.clear()
				metas.clear()
				try:
					if attempt > 0:
						await asyncio.sleep(1.5)

					async def _stream_batch() -> None:
						comm = edge_tts.Communicate(
							joined_text,
							voice_name,
							boundary='SentenceBoundary',
							connector=connector,
							connect_timeout=8,
							receive_timeout=14,
							max_retries=0,
						)
						async for chunk in comm.stream():
							if chunk['type'] == 'audio':
								audio_buf.extend(chunk['data'])
							elif chunk['type'] == 'SentenceBoundary':
								metas.append(chunk)

					await asyncio.wait_for(_stream_batch(), timeout=18.0)
					if len(audio_buf) >= 288 and metas:
						batch_ok = True
						break
				except Exception:
					continue

			if batch_ok:
				sliced = _slice_batched_edge_mp3(batch, bytes(audio_buf), metas, out_dir)
				for p_idx, _ in batch:
					if p_idx in sliced:
						results[p_idx] = sliced[p_idx]
						completed += 1
					else:
						failed_indices.append(p_idx)
				pct = p_start + int((p_end - p_start) * (completed / max(1, len(valid_items))))
				emit_progress(pct, f'Đang tạo giọng AI ({completed}/{len(valid_items)} câu)...')
			else:
				rate_limited_hard = True
				failed_indices.extend(idx for idx, _ in batch)
	finally:
		await connector.close()

	return results, failed_indices


def prepare_ref_audio_wav(ref_path: str, out_dir: Path) -> str:
	"""Convert any ref audio/video into a clean mono 24kHz WAV (trimmed to 10s max) for VieNeu voice cloning."""
	ref_wav = str(out_dir / 'vieneu_ref.wav')
	ffmpeg = get_ffmpeg()
	subprocess.run(
		[ffmpeg, '-y', '-v', 'error', '-t', '10', '-i', ref_path, '-vn', '-ac', '1', '-ar', '24000', '-c:a', 'pcm_s16le', ref_wav],
		check=True,
		creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
	)
	return ref_wav


def _init_vieneu_engine(prefer_nano: bool = False):
	from vieneu import Vieneu

	threads = get_physical_cpu_cores()
	onnx_dir = str(VIENEU_ONNX_DIR) if VIENEU_ONNX_DIR.is_dir() else None

	# Try instant offline load from local HF cache first to avoid 10s+ Hub metadata checks
	prev_offline = os.environ.get('HF_HUB_OFFLINE')
	if prefer_nano:
		try:
			os.environ['HF_HUB_OFFLINE'] = '1'
			return Vieneu(mode='v3nano', threads=threads), True
		except Exception:
			if prev_offline is None:
				os.environ.pop('HF_HUB_OFFLINE', None)
			else:
				os.environ['HF_HUB_OFFLINE'] = prev_offline
		try:
			return Vieneu(mode='v3nano', threads=threads), True
		except Exception:
			pass
	else:
		if prev_offline is None:
			os.environ.pop('HF_HUB_OFFLINE', None)

	try:
		os.environ['HF_HUB_OFFLINE'] = '1'
		tts = Vieneu(mode='v3turbo', onnx_dir=onnx_dir, threads=threads) if onnx_dir else Vieneu(mode='v3turbo', threads=threads)
		return tts, False
	except Exception:
		if prev_offline is None:
			os.environ.pop('HF_HUB_OFFLINE', None)
		else:
			os.environ['HF_HUB_OFFLINE'] = prev_offline
	tts = Vieneu(mode='v3turbo', onnx_dir=onnx_dir, threads=threads) if onnx_dir else Vieneu(mode='v3turbo', threads=threads)
	return tts, False


def synthesize_vieneu_local(
	phrases: List[Tuple[float, float, str]],
	out_dir: Path,
	vieneu_voice: Optional[str] = None,
	ref_audio: Optional[str] = None,
	progress_range: Tuple[int, int] = (65, 88),
	fast_cpu_fallback: bool = False,
) -> List[Optional[Path]]:
	p_start, p_end = progress_range
	total = max(1, len(phrases))
	cores = get_physical_cpu_cores()
	use_nano = bool(fast_cpu_fallback and not ref_audio and cores <= 4)

	emit_progress(p_start, 'Đang nạp mô hình giọng nói AI Offline (VieNeu-TTS)...')
	prev_offline = os.environ.get('HF_HUB_OFFLINE')
	try:
		tts, is_nano = _init_vieneu_engine(prefer_nano=use_nano)
	finally:
		if prev_offline is None:
			os.environ.pop('HF_HUB_OFFLINE', None)
		else:
			os.environ['HF_HUB_OFFLINE'] = prev_offline

	sr = int(getattr(tts, 'sample_rate', 24000 if is_nano else 48000))

	prepared_ref: Optional[str] = None
	if ref_audio:
		if not os.path.isfile(ref_audio):
			raise RuntimeError(f'Không tìm thấy file giọng mẫu: {ref_audio}')
		prepared_ref = prepare_ref_audio_wav(ref_audio, out_dir)
		print(f'Đang tạo {len(phrases)} câu bằng VieNeu-TTS (Nhái giọng từ {Path(ref_audio).name})...', flush=True)
	else:
		chosen = vieneu_voice or 'Trúc Ly'
		mode_lbl = 'v3-Nano tốc độ cao' if is_nano else 'v3-Turbo'
		print(f'Đang tạo {len(phrases)} câu bằng VieNeu-TTS Offline ({mode_lbl} — Giọng: {chosen})...', flush=True)

	wav_paths: List[Optional[Path]] = []
	for i, (_, _, text) in enumerate(phrases):
		clean_text = re.sub(r'\s+', ' ', text).strip()
		if not clean_text or not re.search(r'[\wÀ-ỹ]', clean_text):
			wav_paths.append(None)
			continue
		if prepared_ref:
			audio = tts.infer(clean_text, ref_audio=prepared_ref, apply_watermark=False)
		elif is_nano:
			audio = tts.infer(clean_text, voice=(vieneu_voice or 'Trúc Ly'), steps=8, sway=-1.0)
		else:
			audio = tts.infer(clean_text, voice=(vieneu_voice or 'Trúc Ly'), apply_watermark=False)
		audio = np.asarray(audio, dtype=np.float32).flatten()
		if audio.size == 0:
			wav_paths.append(None)
			continue
		out_wav = out_dir / f'seg_{i:04d}.wav'
		pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
		with wave.open(str(out_wav), 'wb') as wf:
			wf.setnchannels(1)
			wf.setsampwidth(2)
			wf.setframerate(sr)
			wf.writeframes(pcm16.tobytes())
		wav_paths.append(out_wav)
		pct = p_start + int((p_end - p_start) * ((i + 1) / total))
		emit_progress(pct, f'Đang tạo giọng AI Offline ({i + 1}/{len(phrases)} câu)...')
	return wav_paths


def synthesize_segments(
	phrases: List[Tuple[float, float, str]],
	voice_key: str,
	out_dir: Path,
	vieneu_voice: Optional[str] = None,
	ref_audio: Optional[str] = None,
	progress_range: Tuple[int, int] = (65, 88),
) -> List[Optional[Path]]:
	if voice_key == 'vieneu_preset':
		return synthesize_vieneu_local(phrases, out_dir, vieneu_voice=vieneu_voice or 'Trúc Ly', progress_range=progress_range)
	if voice_key == 'vieneu_clone':
		return synthesize_vieneu_local(phrases, out_dir, ref_audio=ref_audio, progress_range=progress_range)

	voice_name = EDGE_VOICE_MAP.get(voice_key, 'vi-VN-HoaiMyNeural')
	print(f'Đang tạo {len(phrases)} câu bằng giọng {voice_name} (chế độ gộp lô chống nghẽn)...', flush=True)
	paths, failed_indices = asyncio.run(synthesize_edge_online(phrases, voice_name, out_dir, progress_range=progress_range))
	if failed_indices:
		# Note: 'Đức Trí' (Nam) and 'Trúc Ly' (Nữ) exist in BOTH VieNeu v3-Nano and v3-Turbo!
		fallback_voice = 'Đức Trí' if voice_key == 'ai_vi_namminh' else 'Trúc Ly'
		print(
			f'Máy chủ Microsoft Edge TTS đang chặn/giới hạn IP này (mã 1006, còn {len(failed_indices)}/{len(phrases)} câu) '
			f'— tự động chuyển sang giọng AI Offline VieNeu-TTS ({fallback_voice}) để hoàn tất không gián đoạn...',
			flush=True,
		)
		sub_phrases = [phrases[idx] for idx in failed_indices]
		p_start, p_end = progress_range
		done_ratio = max(0.0, (len(phrases) - len(failed_indices)) / max(1, len(phrases)))
		fb_start = p_start + int((p_end - p_start) * done_ratio)
		fb_paths = synthesize_vieneu_local(
			sub_phrases,
			out_dir,
			vieneu_voice=fallback_voice,
			progress_range=(fb_start, p_end),
			fast_cpu_fallback=True,
		)
		for idx_pos, orig_idx in enumerate(failed_indices):
			fb_p = fb_paths[idx_pos]
			if fb_p is not None and fb_p.is_file():
				final_wav = out_dir / f'seg_fb_{orig_idx:04d}.wav'
				try:
					os.replace(str(fb_p), str(final_wav))
					paths[orig_idx] = final_wav
				except OSError:
					paths[orig_idx] = fb_p
	return paths


def decode_and_trim_silence(audio_path: Path, thresh: float = 0.008) -> np.ndarray:
	ffmpeg = get_ffmpeg()
	raw = subprocess.check_output(
		[ffmpeg, '-v', 'error', '-i', str(audio_path), '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 'f32le', '-'],
		creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
	)
	samples = np.frombuffer(raw, dtype=np.float32).copy()
	if samples.size == 0:
		return samples

	mask = np.abs(samples) > thresh
	if not np.any(mask):
		return samples

	idx = np.where(mask)[0]
	pad = int(0.02 * SAMPLE_RATE)
	start_idx = max(0, int(idx[0]) - pad)
	end_idx = min(samples.size, int(idx[-1]) + pad)
	trimmed = samples[start_idx:end_idx]

	fade = min(int(0.012 * SAMPLE_RATE), trimmed.size // 4)
	if fade > 4:
		trimmed[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
		trimmed[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
	return trimmed


def write_wav_float_to_int16(wav_path: str, samples: np.ndarray) -> None:
	clipped = np.clip(samples, -1.0, 1.0)
	pcm16 = (clipped * 32767.0).astype(np.int16)
	with wave.open(wav_path, 'wb') as wf:
		wf.setnchannels(1)
		wf.setsampwidth(2)
		wf.setframerate(SAMPLE_RATE)
		wf.writeframes(pcm16.tobytes())


def warp_segment_with_rubberband(samples: np.ndarray, tempo: float, semitones: int, tmp_dir: Path, idx: int) -> np.ndarray:
	need_tempo = abs(tempo - 1.0) > 0.015
	need_pitch = semitones != 0
	if not need_tempo and not need_pitch:
		return samples

	in_wav = tmp_dir / f'rb_in_{idx:04d}.wav'
	write_wav_float_to_int16(str(in_wav), samples)

	opts = []
	if need_tempo:
		opts.append(f'tempo={tempo:.4f}')
	if need_pitch:
		pitch_ratio = 2.0 ** (semitones / 12.0)
		opts.append(f'pitch={pitch_ratio:.4f}')
	af = 'rubberband=' + ':'.join(opts)

	ffmpeg = get_ffmpeg()
	raw = subprocess.check_output(
		[ffmpeg, '-v', 'error', '-i', str(in_wav), '-af', af, '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 'f32le', '-'],
		creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
	)
	out_samples = np.frombuffer(raw, dtype=np.float32).copy()
	try:
		in_wav.unlink(missing_ok=True)
	except OSError:
		pass
	return out_samples


def build_synced_voice_wav(
	media_path: str,
	voice_key: str,
	output_wav: str,
	semitones: int = 0,
	speed_pct: int = 0,
	max_duration: Optional[float] = None,
	script_file: Optional[str] = None,
	save_transcript: Optional[str] = None,
	vieneu_voice: Optional[str] = None,
	ref_audio: Optional[str] = None,
	source_lang: str = 'auto',
	translate_to: str = 'none',
) -> int:
	full_dur = get_media_duration(media_path)
	total_dur = min(full_dur, max_duration) if (max_duration and max_duration > 0) else full_dur

	custom_text = ''
	if script_file and os.path.isfile(script_file):
		custom_text = Path(script_file).read_text(encoding='utf-8-sig', errors='replace').strip()
	elif save_transcript and os.path.isfile(save_transcript) and max_duration is None:
		custom_text = Path(save_transcript).read_text(encoding='utf-8-sig', errors='replace').strip()
		if custom_text:
			print(f'Tái sử dụng lời thoại đã lưu: {save_transcript}', flush=True)

	if custom_text:
		phrases = parse_custom_script(custom_text, total_dur, fallback_media=media_path)
		phrases = [(st, en, tx) for (st, en, tx) in phrases if st < total_dur]
		tts_range = (5, 80)
	else:
		print('Đang nhận diện lời nói và nhịp thời gian từ video gốc...', flush=True)
		phrases = transcribe_phrases(
			media_path,
			max_duration=total_dur,
			source_lang=source_lang,
			translate_to=translate_to,
			progress_range=(0, 62),
		)
		if phrases and save_transcript and max_duration is None:
			try:
				Path(save_transcript).write_text(format_phrases_text(phrases), encoding='utf-8')
				print(f'Đã lưu riêng lời thoại: {save_transcript}', flush=True)
			except OSError:
				pass
		tts_range = (62, 86)

	if not phrases:
		print('Không phát hiện lời nói tiếng Việt trong đoạn video.', flush=True)
		return 2

	with tempfile.TemporaryDirectory(prefix='df_aidub_') as tmp:
		tmp_dir = Path(tmp)
		seg_paths = synthesize_segments(
			phrases,
			voice_key,
			tmp_dir,
			vieneu_voice=vieneu_voice,
			ref_audio=ref_audio,
			progress_range=tts_range,
		)

		extra_tail = int(4.0 * SAMPLE_RATE) if (max_duration and speed_pct < 0) else int(0.5 * SAMPLE_RATE)
		master_len = int(total_dur * SAMPLE_RATE) + extra_tail
		master = np.zeros(master_len, dtype=np.float32)
		mix_start = tts_range[1]
		mix_end = 95
		total_p = max(1, len(phrases))
		speed_factor = max(0.50, min(2.00, 1.0 + (speed_pct / 100.0)))
		if speed_pct != 0:
			print(f'Áp dụng tốc độ đọc tùy chỉnh: {speed_pct:+d}% (hệ số x{speed_factor:.2f})...', flush=True)
		last_written_sample = 0

		for i, ((start_t, end_t, text), seg_path) in enumerate(zip(phrases, seg_paths)):
			if seg_path is None:
				continue
			seg_pcm = decode_and_trim_silence(seg_path)
			if seg_pcm.size == 0:
				continue

			tts_dur = seg_pcm.size / SAMPLE_RATE
			slot_dur = max(end_t - start_t, 0.35)
			next_start = phrases[i + 1][0] if (i + 1 < len(phrases)) else (
				(total_dur + 3.5) if (max_duration and speed_pct < 0) else total_dur
			)
			max_available = max(next_start - start_t - 0.04, 0.35)

			desired_dur = min(max(slot_dur, tts_dur * 0.80), max_available)
			base_tempo = tts_dur / max(desired_dur, 0.25)
			if tts_dur > max_available:
				base_tempo = max(base_tempo, tts_dur / max_available)
			base_tempo = float(np.clip(base_tempo, 0.82, 1.80))

			tempo = base_tempo * speed_factor
			if speed_pct < 0:
				# Prevent slowed-down speech from colliding into the next sentence and getting cut mid-word
				min_fit_tempo = tts_dur / max(max_available, 0.35)
				tempo = max(tempo, min_fit_tempo)
			tempo = float(np.clip(tempo, 0.45, 2.80))

			warped = warp_segment_with_rubberband(seg_pcm, tempo=tempo, semitones=semitones, tmp_dir=tmp_dir, idx=i)
			start_sample = max(0, int(start_t * SAMPLE_RATE))
			max_samples_fit = max(0, master.size - start_sample)
			if i + 1 < len(phrases):
				hard_limit = max(0, int((phrases[i + 1][0] - 0.02) * SAMPLE_RATE) - start_sample)
				max_samples_fit = min(max_samples_fit, hard_limit)

			if warped.size > max_samples_fit and max_samples_fit > 100:
				warped = warped[:max_samples_fit]
				fade_end = min(int(0.015 * SAMPLE_RATE), warped.size // 4)
				if fade_end > 4:
					warped[-fade_end:] *= np.linspace(1.0, 0.0, fade_end, dtype=np.float32)

			end_sample = start_sample + warped.size
			if end_sample <= master.size and warped.size > 0:
				master[start_sample:end_sample] += warped
				last_written_sample = max(last_written_sample, end_sample)
			pct = mix_start + int((mix_end - mix_start) * ((i + 1) / total_p))
			emit_progress(pct, f'Đang căn nhịp giọng ({i + 1}/{len(phrases)} câu)...')
			if i < 5 or (i + 1) % 10 == 0 or i + 1 == len(phrases):
				print(f'  + [{start_t:.2f}s - {end_t:.2f}s] (x{tempo:.2f}) {text}', flush=True)

		exact_len = int(total_dur * SAMPLE_RATE)
		if max_duration and speed_pct < 0 and last_written_sample > exact_len:
			master = master[: min(master.size, last_written_sample + int(0.1 * SAMPLE_RATE))]
		else:
			master = master[:exact_len]
		peak = float(np.max(np.abs(master))) if master.size else 0.0
		if peak > 0.96:
			master *= 0.94 / peak
		elif 0.01 < peak < 0.55:
			master *= min(0.85 / peak, 1.8)

		write_wav_float_to_int16(output_wav, master)
	return 0


def main() -> int:
	parser = argparse.ArgumentParser()
	parser.add_argument('--action', choices=['transcribe', 'translate-script', 'preview', 'mux'], required=True)
	parser.add_argument('--input', default='')
	parser.add_argument('--output', default='')
	parser.add_argument('--voice', default='ai_vi_hoaimy')
	parser.add_argument('--pitch', type=int, default=0)
	parser.add_argument('--speed', type=int, default=0)
	parser.add_argument('--duration', type=float, default=0.0)
	parser.add_argument('--script-file', default='')
	parser.add_argument('--save-transcript', default='')
	parser.add_argument('--save-voice-wav', default='')
	parser.add_argument('--vieneu-voice', default='')
	parser.add_argument('--ref-audio', default='')
	parser.add_argument('--source-lang', default='auto')
	parser.add_argument('--translate-to', default='none')
	args = parser.parse_args()

	if args.action == 'translate-script':
		raw_txt = Path(args.script_file).read_text(encoding='utf-8-sig', errors='replace') if args.script_file and os.path.isfile(args.script_file) else ''
		out_lines: List[str] = []
		timed_re = re.compile(r'^(\[?\s*\d+(?:\.\d+)?\s*(?:s)?\s*[-–>to]+\s*\d+(?:\.\d+)?\s*(?:s)?\s*\]?\s*[:\-]?\s*)(.+)$')
		for ln in raw_txt.splitlines():
			s = ln.strip()
			if not s:
				continue
			m = timed_re.match(s)
			if m:
				prefix, body = m.group(1), m.group(2).strip()
				tr = translate_text(body, target_lang=args.translate_to, source_lang=args.source_lang)
				out_lines.append(f'{prefix}{tr}')
			else:
				tr = translate_text(s, target_lang=args.translate_to, source_lang=args.source_lang)
				out_lines.append(tr)
		res_txt = '\n'.join(out_lines)
		if args.output:
			Path(args.output).write_text(res_txt, encoding='utf-8')
		else:
			print(res_txt)
		return 0

	if args.action == 'transcribe':
		dur = args.duration if args.duration > 0 else None
		phrases = transcribe_phrases(
			args.input,
			max_duration=dur,
			source_lang=args.source_lang,
			translate_to=args.translate_to,
		)
		if args.save_transcript and phrases:
			try:
				Path(args.save_transcript).write_text(format_phrases_text(phrases), encoding='utf-8')
			except OSError:
				pass
		payload = [{'start': round(st, 2), 'end': round(en, 2), 'text': tx} for st, en, tx in phrases]
		if args.output:
			Path(args.output).write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
		else:
			print(json.dumps(payload, ensure_ascii=False))
		return 0

	if args.action == 'preview':
		dur = args.duration if args.duration > 0 else 9.0
		return build_synced_voice_wav(
			media_path=args.input,
			voice_key=args.voice,
			output_wav=args.output,
			semitones=args.pitch,
			speed_pct=args.speed,
			max_duration=dur,
			script_file=args.script_file or None,
			save_transcript=None,
			vieneu_voice=args.vieneu_voice or None,
			ref_audio=args.ref_audio or None,
			source_lang=args.source_lang,
			translate_to=args.translate_to,
		)

	if args.action == 'mux':
		with tempfile.TemporaryDirectory(prefix='df_aimux_') as tmp:
			wav_path = args.save_voice_wav or str(Path(tmp) / 'synced_voice.wav')
			rc = build_synced_voice_wav(
				media_path=args.input,
				voice_key=args.voice,
				output_wav=wav_path,
				semitones=args.pitch,
				speed_pct=args.speed,
				max_duration=None,
				script_file=args.script_file or None,
				save_transcript=args.save_transcript or None,
				vieneu_voice=args.vieneu_voice or None,
				ref_audio=args.ref_audio or None,
				source_lang=args.source_lang,
				translate_to=args.translate_to,
			)
			if rc != 0:
				return rc
			if args.save_voice_wav:
				print(f'Đã lưu riêng file giọng nói: {wav_path}', flush=True)
			emit_progress(96, 'Đang ghép giọng mới vào video...')
			ffmpeg = get_ffmpeg()
			cmd = [
				ffmpeg,
				'-y',
				'-i',
				args.input,
				'-i',
				wav_path,
				'-map',
				'0:v:0',
				'-map',
				'1:a:0',
				'-c:v',
				'copy',
				'-c:a',
				'aac',
				'-b:a',
				'192k',
				'-movflags',
				'+faststart',
				'-shortest',
				args.output,
			]
			proc = subprocess.run(cmd, capture_output=True, text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
			if proc.returncode != 0:
				print(proc.stderr[-400:], file=sys.stderr)
				return proc.returncode
			emit_progress(100, 'Hoàn tất ghép giọng nói!')
			return 0

	return 1


if __name__ == '__main__':
	sys.exit(main())
