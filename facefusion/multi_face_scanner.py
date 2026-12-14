import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

for _stream in (sys.stdout, sys.stderr):
	if _stream is not None and hasattr(_stream, 'reconfigure'):
		try:
			_stream.reconfigure(encoding='utf-8', errors='replace')
		except Exception:
			pass

BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
	sys.path.insert(0, str(BASE_DIR))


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

import cv2
import numpy as np


def cv2_imread_unicode(path: str) -> Optional[np.ndarray]:
	try:
		data = np.fromfile(path, dtype=np.uint8)
		if data.size == 0:
			return None
		return cv2.imdecode(data, cv2.IMREAD_COLOR)
	except Exception:
		return None


def cv2_imwrite_unicode(path: str, img: np.ndarray) -> bool:
	ext = Path(path).suffix.lower() or '.jpg'
	ok, buf = cv2.imencode(ext, img)
	if not ok:
		return False
	buf.tofile(path)
	return True


def crop_face_thumb(frame: np.ndarray, bbox: np.ndarray, out_path: Path) -> None:
	h, w = frame.shape[:2]
	x1, y1, x2, y2 = [float(v) for v in bbox]
	bw, bh = x2 - x1, y2 - y1
	pad_x = bw * 0.25
	pad_y = bh * 0.25
	cx1 = max(0, int(round(x1 - pad_x)))
	cy1 = max(0, int(round(y1 - pad_y)))
	cx2 = min(w, int(round(x2 + pad_x)))
	cy2 = min(h, int(round(y2 + pad_y)))
	crop = frame[cy1:cy2, cx1:cx2]
	if crop.size == 0:
		crop = frame
	thumb = cv2.resize(crop, (112, 112), interpolation=cv2.INTER_AREA)
	cv2_imwrite_unicode(str(out_path), thumb)


def scan_unique_faces(media_path: str, thumb_dir: Path, provider: str = 'cuda') -> List[Dict]:
	from facefusion import state_manager
	from facefusion.args import apply_args
	from facefusion.face_creator import get_many_faces
	from facefusion.face_selector import sort_faces_by_order
	from facefusion.program import create_program

	program = create_program()
	default_args = vars(program.parse_args(['run']))
	apply_args(default_args, state_manager.init_item)
	state_manager.init_item('execution_providers', [provider])
	state_manager.init_item('face_selector_order', 'left-right')

	ext = Path(media_path).suffix.lower()
	sampled_frames: List[tuple] = []
	if ext in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
		img = cv2_imread_unicode(media_path)
		if img is not None:
			sampled_frames.append((0, img))
	else:
		cap = cv2.VideoCapture(media_path)
		total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
		if total > 12:
			indices = sorted({min(total - 1, int(total * r)) for r in (0.04, 0.16, 0.30, 0.45, 0.60, 0.75, 0.88)})
			for idx in indices:
				cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
				ok, fr = cap.read()
				if ok and fr is not None:
					sampled_frames.append((idx, fr))
		else:
			ok, fr = cap.read()
			if ok and fr is not None:
				sampled_frames.append((0, fr))
		cap.release()

	if not sampled_frames:
		return []

	thumb_dir.mkdir(parents=True, exist_ok=True)
	clusters: List[Dict] = []

	for frame_idx, frame in sampled_frames:
		faces = get_many_faces([frame])
		faces = sort_faces_by_order(faces, 'left-right')
		for pos, face in enumerate(faces):
			emb = getattr(face, 'embedding_norm', None)
			if emb is None:
				emb = getattr(face, 'embedding', None)
			if emb is None:
				continue
			emb = np.asarray(emb, dtype=np.float32)
			norm = float(np.linalg.norm(emb))
			if norm > 0:
				emb = emb / norm
			bbox = np.asarray(face.bounding_box, dtype=np.float32)
			area = float(max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
			det_score = float(face.score_set.get('detector', 0.5)) if hasattr(face, 'score_set') else 0.5
			quality = area * det_score

			matched = None
			best_sim = 0.0
			for cl in clusters:
				sim = float(np.dot(emb, cl['embedding']))
				if sim > 0.52 and sim > best_sim:
					best_sim = sim
					matched = cl

			if matched is None:
				clusters.append({
					'embedding': emb,
					'frame': frame_idx,
					'position': pos,
					'quality': quality,
					'bbox': bbox,
					'frame_img': frame,
					'count': 1,
				})
			else:
				matched['count'] += 1
				if quality > matched['quality']:
					matched['frame'] = frame_idx
					matched['position'] = pos
					matched['quality'] = quality
					matched['bbox'] = bbox
					matched['frame_img'] = frame

	# Sort characters by first appearance / left-to-right position
	clusters.sort(key=lambda c: (c['frame'], c['position']))

	results: List[Dict] = []
	for idx, cl in enumerate(clusters, start=1):
		thumb_path = thumb_dir / f'char_{idx}.jpg'
		crop_face_thumb(cl['frame_img'], cl['bbox'], thumb_path)
		results.append({
			'id': idx,
			'frame': int(cl['frame']),
			'position': int(cl['position']),
			'thumb': str(thumb_path),
			'count': int(cl['count']),
		})
	return results


def main() -> int:
	parser = argparse.ArgumentParser()
	parser.add_argument('--input', required=True)
	parser.add_argument('--output', required=True)
	parser.add_argument('--thumb-dir', required=True)
	parser.add_argument('--provider', default='cuda')
	args = parser.parse_args()

	items = scan_unique_faces(args.input, Path(args.thumb_dir), provider=args.provider)
	Path(args.output).write_text(json.dumps(items, ensure_ascii=False), encoding='utf-8')
	return 0


if __name__ == '__main__':
	sys.exit(main())
