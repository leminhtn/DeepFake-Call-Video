import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import List, Optional, Tuple

for _stream in (sys.stdout, sys.stderr):
	if _stream is not None and hasattr(_stream, 'reconfigure'):
		try:
			_stream.reconfigure(encoding='utf-8', errors='replace')
		except Exception:
			pass

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
	sys.path.insert(0, str(BASE_DIR))

import ai_voice_dubber as dubber


def cv2_imread_unicode(path: str) -> Optional[np.ndarray]:
	try:
		data = np.fromfile(path, dtype=np.uint8)
		if data.size == 0:
			return None
		return cv2.imdecode(data, cv2.IMREAD_COLOR)
	except Exception:
		return None


def cv2_imwrite_unicode(path: str, img: np.ndarray) -> bool:
	ext = Path(path).suffix.lower() or '.png'
	ok, buf = cv2.imencode(ext, img)
	if not ok:
		return False
	buf.tofile(path)
	return True


def get_video_dimensions(video_path: str) -> Tuple[int, int]:
	ffprobe = dubber.get_ffprobe()
	out = subprocess.check_output(
		[
			ffprobe,
			'-v',
			'error',
			'-select_streams',
			'v:0',
			'-show_entries',
			'stream=width,height:stream_side_data=rotation:stream_tags=rotate',
			'-of',
			'default=noprint_wrappers=1',
			video_path,
		],
		text=True,
		creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
	)
	entries = {}
	for ln in out.splitlines():
		if '=' in ln:
			k, v = ln.split('=', 1)
			entries[k.strip()] = v.strip()
	w = int(entries.get('width', '1280'))
	h = int(entries.get('height', '720'))
	rot = entries.get('rotation') or entries.get('TAG:rotate') or entries.get('rotate')
	if rot:
		try:
			if round(abs(float(rot))) % 180 == 90:
				w, h = h, w
		except ValueError:
			pass
	return w, h


def fmt_srt_time(seconds: float) -> str:
	ms_total = max(0, int(round(seconds * 1000)))
	hrs = ms_total // 3600000
	mins = (ms_total % 3600000) // 60000
	secs = (ms_total % 60000) // 1000
	ms = ms_total % 1000
	return f'{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}'


def fmt_ass_time(seconds: float) -> str:
	cs_total = max(0, int(round(seconds * 100)))
	hrs = cs_total // 360000
	mins = (cs_total % 360000) // 6000
	secs = (cs_total % 6000) // 100
	cs = cs_total % 100
	return f'{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}'


def wrap_subtitle_text(text: str, max_chars_per_line: int) -> str:
	clean = re.sub(r'\s+', ' ', text).strip()
	if not clean:
		return ''
	# Handle CJK languages without spaces
	if ' ' not in clean and len(clean) > max_chars_per_line:
		cjk_limit = max(12, int(max_chars_per_line * 0.65))
		lines = [clean[i:i + cjk_limit] for i in range(0, len(clean), cjk_limit)]
		return '\\N'.join(lines)
	words = clean.split(' ')
	lines: List[str] = []
	cur = ''
	for w in words:
		if not cur:
			cur = w
		elif len(cur) + 1 + len(w) <= max_chars_per_line:
			cur = f'{cur} {w}'
		else:
			lines.append(cur)
			cur = w
	if cur:
		lines.append(cur)
	return '\\N'.join(lines)


def write_srt(phrases: List[Tuple[float, float, str]], srt_path: str) -> None:
	blocks: List[str] = []
	for idx, (st, en, tx) in enumerate(phrases, start=1):
		clean = re.sub(r'\s+', ' ', tx).strip()
		if not clean:
			continue
		blocks.append(f'{idx}\n{fmt_srt_time(st)} --> {fmt_srt_time(max(en, st + 0.25))}\n{clean}\n')
	Path(srt_path).write_text('\n'.join(blocks), encoding='utf-8-sig')


def write_ass(
	phrases: List[Tuple[float, float, str]],
	ass_path: str,
	width: int,
	height: int,
	style_key: str = 'white_outline',
	position: str = 'bottom',
	font_scale: float = 1.0,
) -> None:
	is_portrait = height > width
	base_font = int(round((width * (0.056 if is_portrait else 0.038)) * font_scale))
	font_size = max(24, min(base_font, 84))
	max_chars = 26 if is_portrait else 44

	# ASS colors are &HAABBGGRR
	if style_key == 'yellow_outline':
		primary = '&H0000E5FF'
		outline_col = '&H00000000'
		back_col = '&H80000000'
		border_style = 1
		outline_w = max(2, round(font_size * 0.09))
		shadow_w = 2
	elif style_key == 'dark_box':
		primary = '&H00FFFFFF'
		outline_col = '&H96000000'
		back_col = '&H96000000'
		border_style = 3
		outline_w = max(8, round(font_size * 0.22))
		shadow_w = 0
	else:
		primary = '&H00FFFFFF'
		outline_col = '&H00000000'
		back_col = '&H80000000'
		border_style = 1
		outline_w = max(2, round(font_size * 0.09))
		shadow_w = 2

	if position == 'top':
		alignment = 8
		margin_v = int(height * 0.07)
	elif position == 'middle':
		alignment = 5
		margin_v = 20
	else:
		alignment = 2
		margin_v = int(height * 0.08)

	margin_lr = int(width * 0.06)

	header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{font_size},{primary},&H000000FF,{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},{alignment},{margin_lr},{margin_lr},{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
	events: List[str] = []
	for st, en, tx in phrases:
		clean = re.sub(r'\s+', ' ', tx).strip()
		if not clean:
			continue
		safe = clean.replace('{', '(').replace('}', ')')
		wrapped = wrap_subtitle_text(safe, max_chars)
		events.append(f'Dialogue: 0,{fmt_ass_time(st)},{fmt_ass_time(max(en, st + 0.25))},Default,,0,0,0,,{wrapped}')

	Path(ass_path).write_text(header + '\n'.join(events) + '\n', encoding='utf-8-sig')


def escape_ffmpeg_filter_path(path_str: str) -> str:
	# FFmpeg filtergraph escaping on Windows: forward slashes + escaped drive colon
	p = Path(path_str).resolve().as_posix()
	p = p.replace(':', '\\:').replace("'", "\\'")
	return p


def clamp_box(x_norm: float, y_norm: float, w_norm: float, h_norm: float, width: int, height: int) -> Tuple[int, int, int, int]:
	x = max(2, min(int(round(x_norm * width)), width - 16))
	y = max(2, min(int(round(y_norm * height)), height - 16))
	w = max(12, min(int(round(w_norm * width)), width - x - 2))
	h = max(12, min(int(round(h_norm * height)), height - y - 2))
	# Make even for blur/crop stability
	w = max(12, w - (w % 2))
	h = max(12, h - (h % 2))
	return x, y, w, h


def process_image_cover(
	input_image: str,
	output_image: str,
	cover_mode: str,
	cover_boxes: List[Tuple[float, float, float, float]],
) -> int:
	img = cv2_imread_unicode(input_image)
	if img is None:
		print(f'Không đọc được ảnh: {input_image}', file=sys.stderr)
		return 1
	height, width = img.shape[:2]
	if cover_mode in ('blur', 'delogo', 'dark_bar') and cover_boxes:
		clamped = [clamp_box(*b, width, height) for b in cover_boxes]
		if cover_mode == 'delogo':
			mask = np.zeros((height, width), dtype=np.uint8)
			for cx, cy, cw, ch in clamped:
				mask[cy:cy + ch, cx:cx + cw] = 255
			img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
		elif cover_mode == 'blur':
			for cx, cy, cw, ch in clamped:
				roi = img[cy:cy + ch, cx:cx + cw]
				k = max(15, (min(cw, ch) // 3) | 1)
				img[cy:cy + ch, cx:cx + cw] = cv2.GaussianBlur(roi, (k, k), 0)
		elif cover_mode == 'dark_bar':
			overlay = img.copy()
			for cx, cy, cw, ch in clamped:
				cv2.rectangle(overlay, (cx, cy), (cx + cw, cy + ch), (0, 0, 0), -1)
			img = cv2.addWeighted(overlay, 0.82, img, 0.18, 0)
	if not cv2_imwrite_unicode(output_image, img):
		print(f'Không ghi được ảnh kết quả: {output_image}', file=sys.stderr)
		return 1
	return 0


def process_subtitles_and_cover(
	input_video: str,
	output_video: str,
	add_subtitle: bool,
	sub_style: str,
	sub_position: str,
	cover_mode: str,
	cover_boxes: List[Tuple[float, float, float, float]],
	script_file: Optional[str] = None,
	save_transcript: Optional[str] = None,
	save_srt: Optional[str] = None,
	source_lang: str = 'auto',
	translate_to: str = 'none',
) -> int:
	if not add_subtitle and (cover_mode == 'none' or not cover_boxes):
		return 0

	if Path(input_video).suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
		return process_image_cover(input_video, output_video, cover_mode, cover_boxes)

	width, height = get_video_dimensions(input_video)
	total_dur = dubber.get_media_duration(input_video)
	phrases: List[Tuple[float, float, str]] = []

	encode_p_start = 5
	if add_subtitle:
		custom_text = ''
		if script_file and os.path.isfile(script_file):
			custom_text = Path(script_file).read_text(encoding='utf-8-sig', errors='replace').strip()
		elif save_transcript and os.path.isfile(save_transcript):
			custom_text = Path(save_transcript).read_text(encoding='utf-8-sig', errors='replace').strip()
			if custom_text:
				print(f'Tái sử dụng lời thoại đã lưu cho phụ đề: {save_transcript}', flush=True)

		if custom_text:
			phrases = dubber.parse_custom_script(custom_text, total_dur, fallback_media=input_video)
		else:
			print('Đang nhận diện lời nói để tạo phụ đề khớp tiếng...', flush=True)
			phrases = dubber.transcribe_phrases(
				input_video,
				source_lang=source_lang,
				translate_to=translate_to,
				progress_range=(0, 45),
			)
			encode_p_start = 45
			if phrases and save_transcript:
				try:
					Path(save_transcript).write_text(dubber.format_phrases_text(phrases), encoding='utf-8')
					print(f'Đã lưu riêng lời thoại: {save_transcript}', flush=True)
				except OSError:
					pass

		if not phrases and cover_mode == 'none':
			print('Không tìm thấy lời thoại để tạo phụ đề.', flush=True)
			return 2

		if phrases and save_srt:
			try:
				write_srt(phrases, save_srt)
				print(f'Đã xuất file phụ đề riêng: {save_srt}', flush=True)
			except OSError:
				pass

	with tempfile.TemporaryDirectory(prefix='df_sub_') as tmp:
		ass_path = str(Path(tmp) / 'subs.ass')
		has_ass = False
		if add_subtitle and phrases:
			write_ass(phrases, ass_path, width, height, style_key=sub_style, position=sub_position)
			has_ass = True

		ffmpeg = dubber.get_ffmpeg()
		use_complex = False
		vf_parts: List[str] = []

		if cover_mode in ('blur', 'delogo', 'dark_bar') and cover_boxes:
			clamped = [clamp_box(*b, width, height) for b in cover_boxes]
			desc = ', '.join(f'({cx},{cy},{cw}x{ch})' for cx, cy, cw, ch in clamped)
			print(f'Áp dụng che/xóa {len(clamped)} vùng ({cover_mode}): {desc}...', flush=True)
			if cover_mode == 'blur':
				use_complex = True
				fc_parts: List[str] = []
				cur_label = '0:v'
				for idx, (cx, cy, cw, ch) in enumerate(clamped):
					nxt = f'v{idx + 1}'
					fc_parts.append(
						f'[{cur_label}]split=2[bg{idx}][fg{idx}];'
						f'[fg{idx}]crop={cw}:{ch}:{cx}:{cy},gblur=sigma=12[bl{idx}];'
						f'[bg{idx}][bl{idx}]overlay={cx}:{cy}[{nxt}]'
					)
					cur_label = nxt
				if has_ass:
					fc_parts.append(f"[{cur_label}]ass='{escape_ffmpeg_filter_path(ass_path)}'[vout]")
				else:
					fc_parts[-1] = fc_parts[-1].rsplit(f'[{cur_label}]', 1)[0] + '[vout]'
				fc = ';'.join(fc_parts)
			elif cover_mode == 'delogo':
				for cx, cy, cw, ch in clamped:
					vf_parts.append(f'delogo=x={cx}:y={cy}:w={cw}:h={ch}:show=0')
			elif cover_mode == 'dark_bar':
				for cx, cy, cw, ch in clamped:
					vf_parts.append(f'drawbox=x={cx}:y={cy}:w={cw}:h={ch}:color=black@0.82:t=fill')

		if not use_complex and has_ass:
			vf_parts.append(f"ass='{escape_ffmpeg_filter_path(ass_path)}'")

		cmd: List[str] = [ffmpeg, '-y', '-i', input_video]
		if use_complex:
			cmd.extend(['-filter_complex', fc, '-map', '[vout]', '-map', '0:a?'])
		elif vf_parts:
			cmd.extend(['-vf', ','.join(vf_parts), '-map', '0:v:0', '-map', '0:a?'])
		else:
			shutil.copy2(input_video, output_video)
			return 0

		cmd.extend([
			'-c:v',
			'libx264',
			'-preset',
			'veryfast',
			'-crf',
			'20',
			'-pix_fmt',
			'yuv420p',
			'-c:a',
			'copy',
			'-movflags',
			'+faststart',
			'-progress',
			'pipe:1',
			'-nostats',
			output_video,
		])

		print('Đang xuất video kèm phụ đề / che phụ đề gốc...', flush=True)
		dubber.emit_progress(encode_p_start, f'Đang xuất video phụ đề / che chữ (00:00 / {dubber.fmt_mmss(total_dur)})...')
		proc = subprocess.Popen(
			cmd,
			stdout=subprocess.PIPE,
			stderr=subprocess.PIPE,
			text=True,
			encoding='utf-8',
			errors='replace',
			creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
		)
		stderr_chunks: List[str] = []

		def _drain_stderr() -> None:
			if proc.stderr is None:
				return
			for err_ln in proc.stderr:
				stderr_chunks.append(err_ln)
				if len(stderr_chunks) > 200:
					stderr_chunks.pop(0)

		err_thread = threading.Thread(target=_drain_stderr, daemon=True)
		err_thread.start()

		last_pct = encode_p_start
		if proc.stdout is not None:
			for ln in proc.stdout:
				ln = ln.strip()
				if ln.startswith('out_time_us='):
					val_str = ln.split('=', 1)[1].strip()
					if val_str.isdigit():
						cur_sec = int(val_str) / 1_000_000.0
						frac = min(1.0, max(0.0, cur_sec / max(total_dur, 0.5)))
						pct = encode_p_start + int((99 - encode_p_start) * frac)
						if pct > last_pct:
							last_pct = pct
							dubber.emit_progress(
								pct,
								f'Đang xuất video phụ đề / che chữ ({dubber.fmt_mmss(cur_sec)} / {dubber.fmt_mmss(total_dur)})...',
							)
				elif ln == 'progress=end':
					dubber.emit_progress(100, 'Hoàn tất xuất video phụ đề / che chữ!')

		rc = proc.wait()
		err_thread.join(timeout=2.0)
		if rc != 0:
			err_text = ''.join(stderr_chunks)
			print(err_text[-500:], file=sys.stderr)
			return rc
	return 0


def _merge_boxes(boxes: List[Tuple[int, int, int, int]], width: int, height: int) -> List[Tuple[int, int, int, int]]:
	if not boxes:
		return []
	gap_x = max(12, int(width * 0.025))
	gap_y = max(10, int(height * 0.022))
	rects = [list(b) for b in boxes]  # [x1, y1, x2, y2]

	changed = True
	while changed:
		changed = False
		merged: List[List[int]] = []
		while rects:
			cur = rects.pop(0)
			i = 0
			while i < len(rects):
				r = rects[i]
				if not (
					cur[2] + gap_x < r[0]
					or r[2] + gap_x < cur[0]
					or cur[3] + gap_y < r[1]
					or r[3] + gap_y < cur[1]
				):
					cur[0] = min(cur[0], r[0])
					cur[1] = min(cur[1], r[1])
					cur[2] = max(cur[2], r[2])
					cur[3] = max(cur[3], r[3])
					rects.pop(i)
					changed = True
				else:
					i += 1
			merged.append(cur)
		rects = merged

	return [(r[0], r[1], r[2], r[3]) for r in rects]


def auto_detect_text_and_logos(media_path: str) -> List[Tuple[float, float, float, float]]:
	from rapidocr_onnxruntime import RapidOCR

	ext = Path(media_path).suffix.lower()
	frames: List[np.ndarray] = []
	if ext in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
		img = cv2_imread_unicode(media_path)
		if img is not None:
			frames.append(img)
	else:
		cap = cv2.VideoCapture(media_path)
		total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
		ratios = (0.10, 0.30, 0.50, 0.70, 0.88)
		if total > 10:
			for r in ratios:
				cap.set(cv2.CAP_PROP_POS_FRAMES, min(total - 1, int(total * r)))
				ok, fr = cap.read()
				if ok and fr is not None:
					frames.append(fr)
		else:
			ok, fr = cap.read()
			if ok and fr is not None:
				frames.append(fr)
		cap.release()

	if not frames:
		return []

	height, width = frames[0].shape[:2]
	raw_boxes: List[Tuple[int, int, int, int]] = []
	pad_x = max(8, int(width * 0.014))
	pad_y = max(6, int(height * 0.010))

	ocr = RapidOCR(use_det=True, use_cls=False, use_rec=False)
	for fr in frames:
		res, _ = ocr(fr, use_det=True, use_cls=False, use_rec=False)
		if not res:
			continue
		for poly in res:
			pts = np.asarray(poly, dtype=np.float32)
			if pts.ndim != 2 or pts.shape[0] < 4:
				continue
			x1 = max(2, int(np.min(pts[:, 0])) - pad_x)
			y1 = max(2, int(np.min(pts[:, 1])) - pad_y)
			x2 = min(width - 2, int(np.max(pts[:, 0])) + pad_x)
			y2 = min(height - 2, int(np.max(pts[:, 1])) + pad_y)
			if (x2 - x1) >= 12 and (y2 - y1) >= 10:
				raw_boxes.append((x1, y1, x2, y2))

	# Detect static corner logos/watermarks across multiple video frames
	if len(frames) >= 3:
		stack = np.stack([f.astype(np.float32) for f in frames], axis=0)
		std_map = np.mean(np.std(stack, axis=0), axis=2)  # (H, W)
		mean_gray = cv2.cvtColor(np.mean(stack, axis=0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
		gx = cv2.Sobel(mean_gray, cv2.CV_32F, 1, 0, ksize=3)
		gy = cv2.Sobel(mean_gray, cv2.CV_32F, 0, 1, ksize=3)
		edge_map = np.sqrt(gx * gx + gy * gy)

		cw = int(width * 0.26)
		ch = int(height * 0.16)
		corners = [
			(0, 0, cw, ch),
			(width - cw, 0, width, ch),
			(0, height - ch, cw, height),
			(width - cw, height - ch, width, height),
		]
		kernel = np.ones((7, 7), np.uint8)
		for cx1, cy1, cx2, cy2 in corners:
			sub_std = std_map[cy1:cy2, cx1:cx2]
			sub_edge = edge_map[cy1:cy2, cx1:cx2]
			mask = ((sub_std < 5.0) & (sub_edge > 18.0)).astype(np.uint8) * 255
			mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
			mask = cv2.dilate(mask, kernel, iterations=1)
			cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
			for c in cnts:
				bx, by, bw, bh = cv2.boundingRect(c)
				if bw >= 22 and bh >= 22 and (bw * bh) <= int(cw * ch * 0.85):
					raw_boxes.append((
						max(2, cx1 + bx - 6),
						max(2, cy1 + by - 6),
						min(width - 2, cx1 + bx + bw + 6),
						min(height - 2, cy1 + by + bh + 6),
					))

	merged = _merge_boxes(raw_boxes, width, height)
	# Filter out huge accidental boxes (> 45% of total frame area)
	norm_boxes: List[Tuple[float, float, float, float]] = []
	for x1, y1, x2, y2 in merged:
		area_ratio = ((x2 - x1) * (y2 - y1)) / max(1, width * height)
		if area_ratio > 0.45:
			continue
		norm_boxes.append((
			round(x1 / width, 4),
			round(y1 / height, 4),
			round((x2 - x1) / width, 4),
			round((y2 - y1) / height, 4),
		))
	return norm_boxes


def main() -> int:
	parser = argparse.ArgumentParser()
	parser.add_argument('--action', choices=['process', 'detect-regions'], default='process')
	parser.add_argument('--input', required=True)
	parser.add_argument('--output', default='')
	parser.add_argument('--add-subtitle', action='store_true')
	parser.add_argument('--sub-style', default='white_outline', choices=['white_outline', 'yellow_outline', 'dark_box'])
	parser.add_argument('--sub-position', default='bottom', choices=['bottom', 'middle', 'top'])
	parser.add_argument('--cover-mode', default='none', choices=['none', 'blur', 'delogo', 'dark_bar'])
	parser.add_argument('--cover-box', default='0.04,0.78,0.92,0.18')
	parser.add_argument('--script-file', default='')
	parser.add_argument('--save-transcript', default='')
	parser.add_argument('--save-srt', default='')
	parser.add_argument('--source-lang', default='auto')
	parser.add_argument('--translate-to', default='none')
	args = parser.parse_args()

	if args.action == 'detect-regions':
		boxes = auto_detect_text_and_logos(args.input)
		payload = [list(b) for b in boxes]
		if args.output:
			Path(args.output).write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
		else:
			print(json.dumps(payload, ensure_ascii=False))
		return 0

	boxes: List[Tuple[float, float, float, float]] = []
	for item in args.cover_box.split(';'):
		item = item.strip()
		if not item:
			continue
		parts = [float(x.strip()) for x in item.split(',')]
		if len(parts) == 4:
			boxes.append((parts[0], parts[1], parts[2], parts[3]))
	if not boxes:
		boxes = [(0.04, 0.78, 0.92, 0.18)]

	return process_subtitles_and_cover(
		input_video=args.input,
		output_video=args.output,
		add_subtitle=args.add_subtitle,
		sub_style=args.sub_style,
		sub_position=args.sub_position,
		cover_mode=args.cover_mode,
		cover_boxes=boxes,
		script_file=args.script_file or None,
		save_transcript=args.save_transcript or None,
		save_srt=args.save_srt or None,
		source_lang=args.source_lang,
		translate_to=args.translate_to,
	)


if __name__ == '__main__':
	sys.exit(main())
