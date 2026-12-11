from typing import Dict, Iterable, List, Tuple

VI_CHOICE_LABELS : Dict[str, Dict[str, str]] =\
{
	'processors':
	{
		'face_swapper': 'Hoán đổi khuôn mặt (face_swapper)',
		'background_remover': 'Tách nền (background_remover)',
		'frame_colorizer': 'Tô màu khung hình (frame_colorizer)',
		'age_modifier': 'Chỉnh sửa độ tuổi (age_modifier)',
		'deep_swapper': 'Hoán đổi mặt sâu (deep_swapper)',
		'expression_restorer': 'Khôi phục biểu cảm (expression_restorer)',
		'face_debugger': 'Gỡ lỗi nhận diện mặt (face_debugger)',
		'face_editor': 'Chỉnh biểu cảm & góc mặt (face_editor)',
		'face_enhancer': 'Làm nét khuôn mặt (face_enhancer)',
		'frame_enhancer': 'Nâng cấp độ phân giải (frame_enhancer)',
		'lip_syncer': 'Khớp khẩu hình miệng (lip_syncer)'
	},
	'background_remover_model':
	{
		'ben_2': 'ben_2 (Tách nền đa dụng)',
		'birefnet_general': 'birefnet_general (Đa dụng độ nét cao)',
		'birefnet_portrait': 'birefnet_portrait (Chân dung / tóc nét cao)',
		'corridor_key_1024': 'corridor_key_1024 (Alpha Matting 1024)',
		'corridor_key_2048': 'corridor_key_2048 (Alpha Matting 2048)',
		'isnet_general': 'isnet_general (Đa dụng chính xác cao)',
		'modnet': 'modnet (Chân dung thời gian thực - mặc định)',
		'ormbg': 'ormbg (Tách nền độ phân giải cao)',
		'rmbg_1.4': 'rmbg_1.4 (BRIA tách nền chuẩn)',
		'rmbg_2.0': 'rmbg_2.0 (BRIA tách viền siêu sạch)',
		'silueta': 'silueta (Tách nền vật thể gọn nhẹ)',
		'u2net_cloth': 'u2net_cloth (Tách riêng quần áo)',
		'u2net_general': 'u2net_general (Đa dụng U2Net)',
		'u2net_human': 'u2net_human (Chuyên biệt cho người)',
		'u2netp': 'u2netp (Siêu nhẹ, tốc độ nhanh)'
	},
	'video_memory_strategy':
	{
		'strict': 'Tiết kiệm VRAM tối đa (strict)',
		'moderate': 'Cân bằng VRAM & tốc độ (moderate)',
		'tolerant': 'Tối đa tốc độ - dùng nhiều VRAM (tolerant)'
	},
	'preview_mode':
	{
		'default': 'Mặc định - xem kết quả (default)',
		'frame-by-frame': 'So sánh từng khung hình (frame-by-frame)',
		'face-by-face': 'So sánh cận cảnh khuôn mặt (face-by-face)'
	},
	'face_selector_mode':
	{
		'many': 'Nhiều khuôn mặt - tất cả (many)',
		'one': 'Một khuôn mặt chính (one)',
		'reference': 'Theo khuôn mặt tham chiếu (reference)'
	},
	'face_selector_order':
	{
		'left-right': 'Trái sang phải (left-right)',
		'right-left': 'Phải sang trái (right-left)',
		'top-bottom': 'Trên xuống dưới (top-bottom)',
		'bottom-top': 'Dưới lên trên (bottom-top)',
		'small-large': 'Mặt nhỏ đến lớn (small-large)',
		'large-small': 'Mặt lớn đến nhỏ (large-small)',
		'best-worst': 'Rõ nét nhất trước (best-worst)',
		'worst-best': 'Kém rõ nhất trước (worst-best)'
	},
	'face_selector_gender':
	{
		'none': 'Không lọc (none)',
		'female': 'Nữ (female)',
		'male': 'Nam (male)'
	},
	'face_selector_race':
	{
		'none': 'Không lọc (none)',
		'auto': 'Tự động khớp mẫu (auto)',
		'white': 'Da trắng - Âu/Mỹ (white)',
		'black': 'Da đen - gốc Phi (black)',
		'latino': 'Mỹ Latinh (latino)',
		'asian': 'Châu Á (asian)',
		'indian': 'Ấn Độ (indian)',
		'arabic': 'Ả Rập / Trung Đông (arabic)'
	},
	'face_occluder_model':
	{
		'many': 'Kết hợp tất cả (many)',
		'xseg_1': 'xseg_1 (Chuẩn, nhẹ nhanh)',
		'xseg_2': 'xseg_2 (Tách vật cản nâng cao)',
		'xseg_3': 'xseg_3 (Tách vật cản phức tạp)'
	},
	'face_parser_model':
	{
		'bisenet_resnet_18': 'bisenet_resnet_18 (Nhẹ, nhanh)',
		'bisenet_resnet_34': 'bisenet_resnet_34 (Chi tiết, chuẩn hơn)'
	},
	'face_mask_types':
	{
		'box': 'Khung vuông (box)',
		'occlusion': 'Tránh vật cản (occlusion)',
		'area': 'Theo vùng mặt (area)',
		'region': 'Theo bộ phận (region)'
	},
	'face_detector_model':
	{
		'many': 'Kết hợp tất cả (many)',
		'retinaface': 'retinaface (Chính xác mặt nhỏ/xa)',
		'scrfd': 'scrfd (Cân bằng tốc độ & chính xác)',
		'yolo_face': 'yolo_face (Nhanh, ổn định - mặc định)',
		'yunet': 'yunet (Siêu nhẹ cho CPU yếu)'
	},
	'face_landmarker_model':
	{
		'many': 'Kết hợp tất cả (many)',
		'2dfan4': '2dfan4 (Chuẩn ổn định - mặc định)',
		'hrffa': 'hrffa (Độ nét cao, góc nghiêng tốt)',
		'peppa_wutz': 'peppa_wutz (Bám tốt biểu cảm mạnh)'
	}
}


def localize_choices(section : str, values : Iterable[str]) -> List[Tuple[str, str]]:
	mapping = VI_CHOICE_LABELS.get(section, {})
	return [ (mapping.get(value, value), value) for value in values ]
