from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_preset_images(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    presets = [
        {"id": "chair-modern", "name": "Eames Lounge Chair", "category": "chair", "color": (59, 130, 246), "symbol": "🪑"},
        {"id": "airplane-jet", "name": "Commercial Jetliner", "category": "airplane", "color": (16, 185, 129), "symbol": "✈️"},
        {"id": "car-sedan", "name": "Sports Sedan", "category": "car", "color": (239, 68, 68), "symbol": "🚗"},
        {"id": "table-dining", "name": "Minimalist Dining Table", "category": "table", "color": (168, 85, 247), "symbol": "🪵"},
    ]

    for p in presets:
        img_path = output_dir / f"{p['id']}.png"
        if not img_path.exists():
            # Create a 400x400 high resolution clean render card
            im = Image.new("RGB", (400, 400), color=(15, 23, 42))  # slate-900 background
            draw = ImageDraw.Draw(im)

            # Draw subtle radial gradient / card border
            r_color = p["color"]
            draw.rectangle([10, 10, 390, 390], outline=(51, 65, 85), width=2)
            
            # Subtle accent glow in center
            for r in range(120, 0, -5):
                alpha = int(30 * (1 - r / 120))
                glow = tuple(int(c * 0.3) for c in r_color)
                draw.ellipse([200 - r, 180 - r, 200 + r, 180 + r], outline=glow, width=2)

            # Draw stylized category silhouette placeholder
            draw.text((200, 180), p["name"][0], fill=p["color"], anchor="mm", font_size=72)
            draw.text((200, 270), p["name"], fill=(241, 245, 249), anchor="mm", font_size=20)
            draw.text((200, 305), f"Category: {p['category'].capitalize()}", fill=(148, 163, 184), anchor="mm", font_size=15)
            draw.text((200, 340), "ShapeNet Core v2 Benchmark", fill=(100, 116, 139), anchor="mm", font_size=12)

            im.save(str(img_path))
            print(f"Created preset image: {img_path}")

if __name__ == "__main__":
    from backend.app.core.config import settings
    create_preset_images(settings.PRESETS_DIR)
