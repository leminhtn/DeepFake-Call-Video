import argparse
import asyncio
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
from typing import List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent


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


def load_whisper_model() -> faster_whisper.WhisperModel:
	model_dir = BASE_DIR / '.assets' / 'models' / 'whisper-small'
	if not model_dir.is_dir():
		model_dir.parent.mkdir(parents=True, exist_ok=True)
		faster_whisper.download_model('small', output_dir=str(model_dir))
	try:
		return faster_whisper.WhisperModel(str(model_dir), device='cuda', compute_type='float16')
	except Exception:
		return faster_whisper.WhisperModel(str(model_dir), device='cpu', compute_type='int8')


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
) -> List[Tuple[float, float, str]]:
	if not phrases or not target_lang or target_lang == 'none':
		return phrases
	if source_lang and source_lang != 'auto' and source_lang == target_lang:
		return phrases

	print(f'Đang dịch {len(phrases)} câu sang ngôn ngữ "{target_lang}"...', flush=True)
	result: List[Tuple[float, float, str]] = []
	for st, en, tx in phrases:
		tr = translate_text(tx, target_lang=target_lang, source_lang=source_lang)
		result.append((st, en, tr))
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
) -> List[Tuple[float, float, str]]:
	import speech_recognition as sr
	from faster_whisper.vad import VadOptions, get_speech_timestamps

	google_lang = GOOGLE_STT_LANG_MAP.get(lang_code, 'km-KH')
	print(f'Dùng bộ nhận diện chuyên dụng Google STT ({google_lang}) cho ngôn ngữ "{lang_code}"...', flush=True)

	vad_opts = VadOptions(min_silence_duration_ms=300, min_speech_duration_ms=250)
	raw_ts = get_speech_timestamps(audio_16k, vad_options=vad_opts, sampling_rate=16000)
	if not raw_ts:
		total_s = audio_16k.size / 16000.0
		raw_ts = [{'start': 0, 'end': audio_16k.size}] if total_s > 0.2 else []

	# Merge very close segments and cap each chunk at ~9s for optimal Google STT accuracy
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
	for s_i, e_i in chunks:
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
	return phrases


def transcribe_phrases(
	media_path: str,
	max_duration: Optional[float] = None,
	source_lang: str = 'auto',
	translate_to: str = 'none',
) -> List[Tuple[float, float, str]]:
	audio_16k = extract_pcm_16k(media_path, max_duration=max_duration)
	if audio_16k.size < 1600:
		return []

	# Khmer, Lao, Myanmar: whisper-small hallucinates/repeats heavily -> use Silero VAD + Google STT directly
	if source_lang in ('km', 'lo', 'my'):
		phrases = transcribe_with_vad_google_stt(audio_16k, source_lang)
		if translate_to and translate_to != 'none' and source_lang != translate_to:
			phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=source_lang)
		return phrases

	model = load_whisper_model()
	lang_arg = None if (not source_lang or source_lang == 'auto') else source_lang
	segments, info = model.transcribe(
		audio_16k,
		language=lang_arg,
		beam_size=5,
		word_timestamps=True,
		condition_on_previous_text=False,
		vad_filter=True,
		vad_parameters={'min_silence_duration_ms': 250},
	)
	detected_lang = getattr(info, 'language', None) or source_lang
	print(f'Ngôn ngữ phát hiện trong video: {detected_lang}', flush=True)

	# If auto-detected Khmer/Lao/Myanmar, switch immediately to Google STT for accurate transcription
	if detected_lang in ('km', 'lo', 'my'):
		del model
		phrases = transcribe_with_vad_google_stt(audio_16k, detected_lang)
		if translate_to and translate_to != 'none' and detected_lang != translate_to:
			phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=detected_lang)
		return phrases

	cjk_punct = (',', '.', '!', '?', ';', ':', '，', '。', '！', '？', '；', '、')
	words = [w for seg in segments for w in (seg.words or []) if w.word and w.word.strip()]
	phrases: List[Tuple[float, float, str]] = []
	if words:
		cur = []
		for w in words:
			if cur:
				gap = w.start - cur[-1].end
				prev_punct = cur[-1].word.strip().endswith(cjk_punct)
				cur_len = w.end - cur[0].start
				if (gap >= 0.38 and cur_len >= 1.1) or gap >= 0.65 or (prev_punct and cur_len >= 2.2) or cur_len >= 5.2:
					text = ''.join(x.word for x in cur).strip()
					if text and re.search(r'[\wÀ-ỹ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text):
						phrases.append((max(0.0, float(cur[0].start)), float(cur[-1].end), text))
					cur = []
			cur.append(w)
		if cur:
			text = ''.join(x.word for x in cur).strip()
			if text and re.search(r'[\wÀ-ỹ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text):
				phrases.append((max(0.0, float(cur[0].start)), float(cur[-1].end), text))
	else:
		for seg in segments:
			text = seg.text.strip()
			if text and re.search(r'[\wÀ-ỹ\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]', text):
				phrases.append((max(0.0, float(seg.start)), float(seg.end), text))

	del model
	if translate_to and translate_to != 'none' and detected_lang != translate_to:
		phrases = translate_phrases(phrases, target_lang=translate_to, source_lang=detected_lang or 'auto')
	return phrases


def format_phrases_text(phrases: List[Tuple[float, float, str]]) -> str:
	return '\n'.join(f'[{st:.2f} - {en:.2f}] {tx}' for st, en, tx in phrases)


def parse_custom_script(script_text: str, total_dur: float, fallback_media: Optional[str] = None) -> List[Tuple[float, float, str]]:
	lines = [ln.strip() for ln in script_text.splitlines() if ln.strip()]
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


async def synthesize_edge_online(phrases: List[Tuple[float, float, str]], voice_name: str, out_dir: Path) -> List[Optional[Path]]:
	mp3_paths: List[Optional[Path]] = []
	for i, (_, _, text) in enumerate(phrases):
		clean_text = re.sub(r'\s+', ' ', text).strip()
		if not clean_text or not re.search(r'[\wÀ-ỹ]', clean_text):
			mp3_paths.append(None)
			continue
		out_mp3 = out_dir / f'seg_{i:04d}.mp3'
		success = False
		last_err: Optional[Exception] = None
		for attempt in range(4):
			try:
				if attempt > 0:
					await asyncio.sleep(0.6 * attempt)
				comm = edge_tts.Communicate(clean_text, voice_name)
				await asyncio.wait_for(comm.save(str(out_mp3)), timeout=30.0)
				if out_mp3.is_file() and out_mp3.stat().st_size > 100:
					success = True
					break
			except Exception as exc:
				last_err = exc
		if not success:
			err_desc = f'{type(last_err).__name__}: {last_err}' if last_err else 'Unknown error'
			raise RuntimeError(f'Không thể tạo giọng đọc cho câu "{clean_text}": {err_desc}')
		mp3_paths.append(out_mp3)
		await asyncio.sleep(0.1)
	return mp3_paths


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


def synthesize_vieneu_local(
	phrases: List[Tuple[float, float, str]],
	out_dir: Path,
	vieneu_voice: Optional[str] = None,
	ref_audio: Optional[str] = None,
) -> List[Optional[Path]]:
	from vieneu import Vieneu

	onnx_dir = str(VIENEU_ONNX_DIR) if VIENEU_ONNX_DIR.is_dir() else None
	tts = Vieneu(mode='v3turbo', onnx_dir=onnx_dir) if onnx_dir else Vieneu(mode='v3turbo')
	sr = int(getattr(tts, 'sample_rate', 48000))

	prepared_ref: Optional[str] = None
	if ref_audio:
		if not os.path.isfile(ref_audio):
			raise RuntimeError(f'Không tìm thấy file giọng mẫu: {ref_audio}')
		prepared_ref = prepare_ref_audio_wav(ref_audio, out_dir)
		print(f'Đang tạo {len(phrases)} câu bằng VieNeu-TTS (Nhái giọng từ {Path(ref_audio).name})...', flush=True)
	else:
		chosen = vieneu_voice or 'Trúc Ly'
		print(f'Đang tạo {len(phrases)} câu bằng VieNeu-TTS cục bộ (Giọng: {chosen})...', flush=True)

	wav_paths: List[Optional[Path]] = []
	for i, (_, _, text) in enumerate(phrases):
		clean_text = re.sub(r'\s+', ' ', text).strip()
		if not clean_text or not re.search(r'[\wÀ-ỹ]', clean_text):
			wav_paths.append(None)
			continue
		if prepared_ref:
			audio = tts.infer(clean_text, ref_audio=prepared_ref, apply_watermark=False)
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
	return wav_paths


def synthesize_segments(
	phrases: List[Tuple[float, float, str]],
	voice_key: str,
	out_dir: Path,
	vieneu_voice: Optional[str] = None,
	ref_audio: Optional[str] = None,
) -> List[Optional[Path]]:
	if voice_key == 'vieneu_preset':
		return synthesize_vieneu_local(phrases, out_dir, vieneu_voice=vieneu_voice or 'Trúc Ly')
	if voice_key == 'vieneu_clone':
		return synthesize_vieneu_local(phrases, out_dir, ref_audio=ref_audio)

	voice_name = EDGE_VOICE_MAP.get(voice_key, 'vi-VN-HoaiMyNeural')
	print(f'Đang tạo {len(phrases)} câu bằng giọng {voice_name}...', flush=True)
	return asyncio.run(synthesize_edge_online(phrases, voice_name, out_dir))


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
	need_tempo = abs(tempo - 1.0) > 0.03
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
		custom_text = Path(script_file).read_text(encoding='utf-8', errors='replace').strip()
	elif save_transcript and os.path.isfile(save_transcript) and max_duration is None:
		custom_text = Path(save_transcript).read_text(encoding='utf-8', errors='replace').strip()
		if custom_text:
			print(f'Tái sử dụng lời thoại đã lưu: {save_transcript}', flush=True)

	if custom_text:
		phrases = parse_custom_script(custom_text, total_dur, fallback_media=media_path)
		phrases = [(st, en, tx) for (st, en, tx) in phrases if st < total_dur]
	else:
		print('Đang nhận diện lời nói và nhịp thời gian từ video gốc...', flush=True)
		phrases = transcribe_phrases(
			media_path,
			max_duration=total_dur,
			source_lang=source_lang,
			translate_to=translate_to,
		)
		if phrases and save_transcript and max_duration is None:
			try:
				Path(save_transcript).write_text(format_phrases_text(phrases), encoding='utf-8')
				print(f'Đã lưu riêng lời thoại: {save_transcript}', flush=True)
			except OSError:
				pass

	if not phrases:
		print('Không phát hiện lời nói tiếng Việt trong đoạn video.', flush=True)
		return 2

	with tempfile.TemporaryDirectory(prefix='df_aidub_') as tmp:
		tmp_dir = Path(tmp)
		seg_paths = synthesize_segments(phrases, voice_key, tmp_dir, vieneu_voice=vieneu_voice, ref_audio=ref_audio)

		master_len = int(total_dur * SAMPLE_RATE) + int(0.5 * SAMPLE_RATE)
		master = np.zeros(master_len, dtype=np.float32)

		for i, ((start_t, end_t, text), seg_path) in enumerate(zip(phrases, seg_paths)):
			if seg_path is None:
				continue
			seg_pcm = decode_and_trim_silence(seg_path)
			if seg_pcm.size == 0:
				continue

			tts_dur = seg_pcm.size / SAMPLE_RATE
			slot_dur = max(end_t - start_t, 0.35)
			next_start = phrases[i + 1][0] if (i + 1 < len(phrases)) else total_dur
			max_available = max(next_start - start_t - 0.04, 0.35)

			desired_dur = min(max(slot_dur, tts_dur * 0.80), max_available)
			tempo = tts_dur / max(desired_dur, 0.25)
			if tts_dur > max_available:
				tempo = max(tempo, tts_dur / max_available)
			tempo = float(np.clip(tempo, 0.82, 1.80))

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
			print(f'  + [{start_t:.2f}s - {end_t:.2f}s] {text}', flush=True)

		exact_len = int(total_dur * SAMPLE_RATE)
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
			return 0

	return 1


if __name__ == '__main__':
	sys.exit(main())
