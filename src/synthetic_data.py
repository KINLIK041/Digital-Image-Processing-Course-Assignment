"""
Synthetic parking lot image generator for initial testing.

Generates images with:
- Asphalt-like ground texture (dark gray with noise)
- White painted parking space lines (regular grid)
- Randomly placed "cars" (~50% occupancy)
- License plate regions on vehicles
- Known ground truth (which spaces are occupied, where plates are)

This enables immediate pipeline testing without real data collection.
"""

import numpy as np
import cv2
from pathlib import Path


def generate_synthetic_parking_lot(
    num_spaces: int = 6,
    width: int = 1200,
    height: int = 800,
    occupancy_ratio: float = 0.5,
    seed: int = None
) -> tuple:
    """
    Generate a synthetic top-down parking lot image.

    Args:
        num_spaces: Number of parking spaces in a row.
        width, height: Output image dimensions.
        occupancy_ratio: Fraction of spaces occupied by vehicles.
        seed: Random seed for reproducibility.

    Returns:
        (image, ground_truth) where ground_truth is a list of dicts:
        [{id, vertices, label, occupied, plate_vertices}, ...]
    """
    if seed is not None:
        np.random.seed(seed)

    # Asphalt ground base: dark gray with texture noise
    ground = np.random.randint(55, 85, (height, width, 3), dtype=np.uint8)

    # Add Perlin-like horizontal streaks (asphalt texture)
    for y in range(0, height, 4):
        streak = np.random.randint(-8, 8)
        band = ground[y:y+4, :, :].astype(np.int16) + streak
        ground[y:y+4, :, :] = np.clip(band, 0, 255).astype(np.uint8)

    # Gaussian blur for smoother ground
    ground = cv2.GaussianBlur(ground, (3, 3), 0.5)

    # Parking area boundaries
    margin_top = 80
    margin_bottom = 80
    margin_left = 60
    margin_right = 60
    usable_width = width - margin_left - margin_right
    usable_height = height - margin_top - margin_bottom
    space_width = usable_width // num_spaces

    line_color = (230, 230, 230)

    # Draw horizontal boundary lines (top and bottom of parking area)
    cv2.line(ground, (margin_left, margin_top),
             (width - margin_right, margin_top), line_color, 3)
    cv2.line(ground, (margin_left, height - margin_bottom),
             (width - margin_right, height - margin_bottom), line_color, 3)

    # Draw vertical divider lines between spaces
    for i in range(1, num_spaces):
        x = margin_left + i * space_width
        cv2.line(ground, (x, margin_top), (x, height - margin_bottom), line_color, 2)

    # Define space ROIs
    spaces = []
    for i in range(num_spaces):
        x0 = margin_left + i * space_width + 5
        x1 = margin_left + (i + 1) * space_width - 5
        y0 = margin_top + 5
        y1 = height - margin_bottom - 5

        vertices = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        label = f"P{i+1}"
        spaces.append({
            "id": i,
            "vertices": vertices,
            "label": label,
            "occupied": False,
            "plate_vertices": None,
        })

    # Car colors (BGR)
    car_colors = [
        (50, 80, 170),    # Red-ish
        (40, 40, 40),     # Dark gray
        (20, 20, 150),    # Blue-ish
        (180, 180, 180),  # White
        (30, 60, 60),     # Dark green-ish
        (80, 60, 40),     # Brown-ish
    ]

    # Place cars in randomly selected spaces
    occupied_indices = np.random.choice(
        num_spaces,
        size=max(1, int(num_spaces * occupancy_ratio)),
        replace=False
    )

    for idx in occupied_indices:
        space = spaces[idx]
        x0, y0 = space["vertices"][0]
        x1, y1 = space["vertices"][2]

        # Car rectangle (slightly smaller than space)
        padding_x = 15
        padding_y = 25
        car_x0 = x0 + padding_x
        car_x1 = x1 - padding_x
        car_y0 = y0 + padding_y + np.random.randint(-10, 20)
        car_y1 = y1 - padding_y + np.random.randint(-20, 10)

        color = car_colors[np.random.randint(0, len(car_colors))]

        # Draw car body (rounded rectangle approximation)
        cv2.rectangle(ground, (car_x0, car_y0), (car_x1, car_y1), color, -1)

        # Draw windshield / windows (darker band near top of car)
        window_y0 = car_y0 + int((car_y1 - car_y0) * 0.25)
        window_y1 = car_y0 + int((car_y1 - car_y0) * 0.42)
        window_color = (30, 30, 30)
        cv2.rectangle(ground, (car_x0 + 8, window_y0),
                     (car_x1 - 8, window_y1), window_color, -1)

        # Add rear windshield
        rear_win_y0 = car_y1 - int((car_y1 - car_y0) * 0.35)
        rear_win_y1 = car_y1 - int((car_y1 - car_y0) * 0.20)
        cv2.rectangle(ground, (car_x0 + 8, rear_win_y0),
                     (car_x1 - 8, rear_win_y1), window_color, -1)

        # Draw license plate (white rectangle at rear of car)
        plate_h = 18
        plate_w = 45
        plate_x0 = car_x0 + (car_x1 - car_x0 - plate_w) // 2
        plate_y0 = car_y1 - plate_h - 5
        plate_x1 = plate_x0 + plate_w
        plate_y1 = plate_y0 + plate_h

        cv2.rectangle(ground, (plate_x0, plate_y0),
                     (plate_x1, plate_y1), (240, 240, 240), -1)
        cv2.rectangle(ground, (plate_x0, plate_y0),
                     (plate_x1, plate_y1), (0, 0, 0), 1)

        # Add fake plate number text
        font = cv2.FONT_HERSHEY_SIMPLEX
        plate_text = f"{chr(65+np.random.randint(0,26))}{np.random.randint(10000,99999)}"
        text_size = cv2.getTextSize(plate_text, font, 0.4, 1)[0]
        text_x = plate_x0 + (plate_w - text_size[0]) // 2
        text_y = plate_y1 - 3
        cv2.putText(ground, plate_text, (text_x, text_y),
                   font, 0.4, (0, 0, 0), 1)

        space["occupied"] = True
        space["plate_vertices"] = [[plate_x0, plate_y0], [plate_x1, plate_y0],
                                    [plate_x1, plate_y1], [plate_x0, plate_y1]]

    # Add random noise and slight dirt spots
    noise = np.random.randint(-5, 5, ground.shape, dtype=np.int16)
    ground = np.clip(ground.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Add a few darker oil-stain spots on the ground
    for _ in range(np.random.randint(3, 8)):
        sx = np.random.randint(margin_left, width - margin_right)
        sy = np.random.randint(margin_top, height - margin_bottom)
        radius = np.random.randint(5, 15)
        spot_color = np.random.randint(30, 55)
        cv2.circle(ground, (sx, sy), radius, (spot_color, spot_color, spot_color), -1)

    return ground, spaces


def generate_test_set(output_dir: str, num_images: int = 5):
    """
    Generate multiple synthetic test images with varying configurations.

    Each image gets a corresponding ROI config entry printed to stdout.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config_entries = {}

    for i in range(num_images):
        num_spaces = np.random.randint(5, 9)
        occupancy = np.random.uniform(0.3, 0.7)
        seed = i * 100

        img, spaces = generate_synthetic_parking_lot(
            num_spaces=num_spaces,
            width=np.random.randint(1000, 1400),
            height=np.random.randint(700, 900),
            occupancy_ratio=occupancy,
            seed=seed,
        )

        filename = f"synthetic_{i:02d}.png"
        filepath = output_path / filename
        cv2.imwrite(str(filepath), img)

        # Build config entry
        config_entries[filename] = {
            "width": img.shape[1],
            "height": img.shape[0],
            "spaces": [
                {
                    "id": s["id"],
                    "vertices": s["vertices"],
                    "label": s["label"],
                }
                for s in spaces
            ]
        }

        occupancy_count = sum(1 for s in spaces if s["occupied"])
        print(f"  {filename}: {num_spaces} spaces, "
              f"{occupancy_count} occupied ({img.shape[1]}x{img.shape[0]})")

    # Print YAML config for copy-paste into parking_rois.yaml
    print("\n--- YAML config preview (copy to config/parking_rois.yaml) ---")
    print(_dict_to_yaml(config_entries))

    return config_entries


def _dict_to_yaml(d: dict, indent: int = 0) -> str:
    """Simple dict-to-YAML converter (avoids pyyaml dependency for preview)."""
    lines = []
    prefix = "  " * indent
    for key, value in d.items():
        if isinstance(value, dict):
            lines.append(f"{prefix}{key}:")
            lines.append(_dict_to_yaml(value, indent + 1))
        elif isinstance(value, list):
            lines.append(f"{prefix}{key}:")
            for item in value:
                if isinstance(item, dict):
                    lines.append(_dict_to_yaml(item, indent + 1))
                else:
                    lines.append(f"{prefix}  - {item}")
        else:
            lines.append(f"{prefix}{key}: {value}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"
    num = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    generate_test_set(output_dir, num_images=num)
