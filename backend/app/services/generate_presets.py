from pathlib import Path
from PIL import Image, ImageDraw

def create_preset_images(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    size = 224

    # 1. Airplane
    img_plane = Image.new("RGB", (size, size), (255, 255, 255))
    draw_p = ImageDraw.Draw(img_plane)
    # Fuselage
    draw_p.ellipse([100, 25, 124, 195], fill=(70, 80, 95))
    # Wings
    draw_p.polygon([(112, 75), (20, 125), (20, 140), (112, 115)], fill=(90, 100, 115))
    draw_p.polygon([(112, 75), (204, 125), (204, 140), (112, 115)], fill=(60, 70, 85))
    # Tail
    draw_p.polygon([(112, 170), (65, 198), (65, 205), (112, 192)], fill=(90, 100, 115))
    draw_p.polygon([(112, 170), (159, 198), (159, 205), (112, 192)], fill=(60, 70, 85))
    # Cockpit windshield
    draw_p.ellipse([105, 40, 119, 62], fill=(30, 40, 55))
    img_plane.save(str(output_dir / "airplane-jet.png"))

    # 2. Car (isometric/perspective side-front view)
    img_car = Image.new("RGB", (size, size), (255, 255, 255))
    draw_c = ImageDraw.Draw(img_car)
    # Body lower chassis
    draw_c.rounded_rectangle([30, 105, 194, 155], radius=10, fill=(180, 40, 40))
    # Cabin roof
    draw_c.polygon([(65, 105), (85, 65), (145, 65), (170, 105)], fill=(150, 30, 30))
    # Windows
    draw_c.polygon([(72, 102), (88, 70), (110, 70), (110, 102)], fill=(40, 60, 80))
    draw_c.polygon([(115, 102), (115, 70), (142, 70), (163, 102)], fill=(40, 60, 80))
    # Wheels
    draw_c.ellipse([50, 140, 82, 172], fill=(30, 30, 35))
    draw_c.ellipse([58, 148, 74, 164], fill=(180, 180, 190))
    draw_c.ellipse([142, 140, 174, 172], fill=(30, 30, 35))
    draw_c.ellipse([150, 148, 166, 164], fill=(180, 180, 190))
    img_car.save(str(output_dir / "car-sedan.png"))

    # 3. Chair (perspective view)
    img_chair = Image.new("RGB", (size, size), (255, 255, 255))
    draw_ch = ImageDraw.Draw(img_chair)
    # Backrest
    draw_ch.rounded_rectangle([72, 35, 152, 110], radius=8, fill=(45, 55, 72))
    # Seat
    draw_ch.polygon([(62, 110), (162, 110), (175, 135), (49, 135)], fill=(60, 70, 90))
    # 4 Legs
    draw_ch.polygon([(52, 135), (58, 135), (46, 195), (40, 195)], fill=(160, 130, 90))
    draw_ch.polygon([(172, 135), (166, 135), (178, 195), (184, 195)], fill=(160, 130, 90))
    draw_ch.polygon([(70, 135), (75, 135), (68, 185), (63, 185)], fill=(120, 95, 65))
    draw_ch.polygon([(154, 135), (149, 135), (156, 185), (161, 185)], fill=(120, 95, 65))
    img_chair.save(str(output_dir / "chair-modern.png"))

    # 4. Chair2 (persective value)
    img_chair2 = Image.new("RGB", (size, size), (255, 255, 255))
    draw_ch2 = ImageDraw.Draw(img_chair2)
    # Backrest
    draw_ch2.rounded_rectangle([72, 35, 152, 110], radius=8, fill=(45, 55, 72))
    # Seat
    draw_ch2.polygon([(62, 110), (162, 110), (175, 135), (49, 135)], fill=(60, 70, 90))
    # 4 Legs
    draw_ch2.polygon([(52, 135), (58, 135), (46, 195), (40, 195)], fill=(160, 130, 90))
    draw_ch2.polygon([(172, 135), (166, 135), (178, 195), (184, 195)], fill=(160, 130, 90))
    draw_ch2.polygon([(70, 135), (75, 135), (68, 185), (63, 185)], fill=(120, 95, 65))
    draw_ch2.polygon([(154, 135), (149, 135), (156, 185), (161, 185)], fill=(120, 95, 65))
    img_chair2.save(str(output_dir / "chair.png"))
    

    print(f"Generated presets in {output_dir}")

if __name__ == "__main__":
    from backend.app.core.config import settings
    create_preset_images(settings.PRESETS_DIR)
