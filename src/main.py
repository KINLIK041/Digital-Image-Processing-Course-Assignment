"""
Parking Space Occupancy Detection & License Plate Region Enhancement System.

Usage:
    # Generate synthetic test data
    python src/main.py --generate-synthetic --num 5

    # Analyze image and recommend parameters
    python src/main.py --image data/raw/photo01.jpg --analyze

    # Interactive ROI selection
    python src/main.py --image data/raw/photo01.jpg --interactive

    # Interactive parameter tuning (real-time preview)
    python src/main.py --image data/raw/photo01.jpg --tune

    # Run pipeline with auto parameters
    python src/main.py --image data/raw/photo01.jpg --auto

    # Run pipeline with manual parameters
    python src/main.py --image data/raw/photo01.jpg --occupancy-threshold 0.25

    # Run method comparison experiments
    python src/main.py --image data/raw/photo01.jpg --compare-edges
    python src/main.py --image data/raw/photo01.jpg --compare-all

    # Skip frequency domain for faster debugging
    python src/main.py --image data/raw/photo01.jpg --no-frequency
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def cmd_generate_synthetic(args):
    from src.synthetic_data import generate_test_set
    output_dir = args.output_dir or "data/synthetic"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    generate_test_set(output_dir, num_images=args.num)
    print(f"Generated {args.num} synthetic images in {output_dir}/")


def cmd_interactive_roi(args):
    from src.config_loader import ParkingROIConfig
    roi_config = ParkingROIConfig(args.config)
    rois = roi_config.interactive_select(args.image)
    image_name = Path(args.image).name
    roi_config.set_rois(image_name, rois)
    roi_config.save()
    print(f"Saved {len(rois)} parking space ROIs for {image_name}")


def cmd_analyze(args):
    from src.auto_params import analyze_and_recommend
    analyze_and_recommend(args.image)


def cmd_tune(args):
    from src.interactive_ui import InteractiveTuner
    tuner = InteractiveTuner(args.image, args.config)
    tuner.run()


def cmd_run_pipeline(args):
    import cv2
    from src.config_loader import ParkingROIConfig
    from src.pipeline import ProcessingPipeline

    roi_config = ParkingROIConfig(args.config)
    image_name = Path(args.image).name
    rois = roi_config.get_rois(image_name)

    if not rois:
        print(f"WARNING: No ROIs defined for {image_name}. "
              f"Use --interactive to define them first.")
        print("Proceeding without parking space detection...")

    # If --auto, analyze image and use recommended parameters
    if args.auto:
        from src.auto_params import ImageAnalyzer, AutoParameterSelector
        img = cv2.imread(args.image)
        analyzer = ImageAnalyzer(img)
        selector = AutoParameterSelector(analyzer)
        auto_config = selector.select_all()
        print("\n自动图像诊断:")
        for issue in analyzer.diagnose():
            print(f"  • {issue}")
        print(f"自动选择: 预处理={'→'.join(auto_config['preprocessing'])}, "
              f"阈值={auto_config['occupancy_threshold']}")

        default_preprocess = auto_config["preprocessing"]
        default_threshold = auto_config["occupancy_threshold"]
    else:
        default_preprocess = args.preprocess or ["grayscale", "clahe", "gaussian_filter"]
        default_threshold = args.occupancy_threshold

    pipeline_config = {
        "preprocessing": default_preprocess,
        "edge_methods": args.edge_methods or ["sobel", "prewitt", "roberts", "canny"],
        "segmentation": args.segmentation or ["otsu", "fixed"],
        "morphology": args.morphology or ["closing", "opening"],
        "frequency": [] if args.no_frequency else (args.freq_methods or [
            "butterworth_lp", "gaussian_lp", "high_freq_emphasis"
        ]),
        "occupancy_method": "combined",
        "occupancy_threshold": default_threshold,
        "auto_threshold": args.auto_threshold or args.auto,
        "output_dir": args.output_dir or "data/outputs",
    }

    pipeline = ProcessingPipeline(pipeline_config)
    results = pipeline.run(args.image, rois)
    print(f"Pipeline complete. {len(results)} stages processed.")
    print(f"Output saved to {pipeline_config['output_dir']}/{Path(args.image).stem}/")


def cmd_compare(args):
    import cv2
    from src.evaluation import Evaluator

    evaluator = Evaluator()
    img = cv2.imread(args.image)
    if img is None:
        print(f"ERROR: Cannot read image {args.image}")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    output_dir = args.output_dir or "data/outputs"
    image_name = Path(args.image).stem

    if args.compare_edges or args.compare_all:
        evaluator.compare_edge_methods(gray, f"{output_dir}/{image_name}")
        print(f"Edge comparison saved to {output_dir}/{image_name}/")

    if args.compare_segmentation or args.compare_all:
        evaluator.compare_segmentation_methods(gray, f"{output_dir}/{image_name}")
        print(f"Segmentation comparison saved to {output_dir}/{image_name}/")

    if args.compare_frequency or args.compare_all:
        evaluator.compare_frequency_methods(gray, f"{output_dir}/{image_name}")
        print(f"Frequency comparison saved to {output_dir}/{image_name}/")

    if args.sweep_params or args.compare_all:
        evaluator.parameter_sweep(gray, f"{output_dir}/{image_name}")
        print(f"Parameter sweep saved to {output_dir}/{image_name}/")


def main():
    parser = argparse.ArgumentParser(
        description="Parking Space Occupancy Detection & License Plate Enhancement"
    )
    parser.add_argument("--image", help="Input image path")
    parser.add_argument("--config", default="config/parking_rois.yaml",
                        help="ROI config file path")
    parser.add_argument("--output-dir", default="data/outputs",
                        help="Output directory")

    # Operation modes
    parser.add_argument("--generate-synthetic", action="store_true",
                        help="Generate synthetic parking lot images")
    parser.add_argument("--num", type=int, default=5,
                        help="Number of synthetic images to generate")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive ROI selection mode")
    parser.add_argument("--analyze", action="store_true",
                        help="Analyze image and recommend optimal parameters")
    parser.add_argument("--tune", action="store_true",
                        help="Interactive parameter tuning with real-time preview")
    parser.add_argument("--auto", action="store_true",
                        help="Automatically select optimal parameters based on image analysis")

    # Pipeline options
    parser.add_argument("--no-frequency", action="store_true",
                        help="Skip frequency domain processing")
    parser.add_argument("--occupancy-threshold", type=float, default=0.35,
                        help="Occupancy classification threshold (0-1, lower = more sensitive)")
    parser.add_argument("--auto-threshold", action="store_true",
                        help="Auto-determine optimal occupancy threshold from score distribution")

    # Method overrides
    parser.add_argument("--preprocess", nargs="+",
                        choices=["grayscale", "hist_eq", "clahe", "contrast_stretch",
                                 "mean_filter", "median_filter", "gaussian_filter"])
    parser.add_argument("--edge-methods", nargs="+",
                        choices=["sobel", "prewitt", "roberts", "canny"])
    parser.add_argument("--segmentation", nargs="+",
                        choices=["fixed", "otsu", "adaptive", "region_growing", "cca"])
    parser.add_argument("--morphology", nargs="+",
                        choices=["erosion", "dilation", "opening", "closing"])
    parser.add_argument("--freq-methods", nargs="+",
                        choices=["ideal_lp", "butterworth_lp", "gaussian_lp",
                                 "high_freq_emphasis", "homomorphic"])

    # Comparison experiments
    parser.add_argument("--compare-edges", action="store_true")
    parser.add_argument("--compare-segmentation", action="store_true")
    parser.add_argument("--compare-frequency", action="store_true")
    parser.add_argument("--sweep-params", action="store_true")
    parser.add_argument("--compare-all", action="store_true")

    args = parser.parse_args()

    if args.generate_synthetic:
        cmd_generate_synthetic(args)
    elif args.analyze:
        if not args.image:
            print("ERROR: --image required for analysis")
            return
        cmd_analyze(args)
    elif args.interactive:
        if not args.image:
            print("ERROR: --image required for interactive mode")
            return
        cmd_interactive_roi(args)
    elif args.tune:
        if not args.image:
            print("ERROR: --image required for tuning mode")
            return
        cmd_tune(args)
    elif args.image and (args.compare_edges or args.compare_segmentation
                         or args.compare_frequency or args.sweep_params
                         or args.compare_all):
        cmd_compare(args)
    elif args.image:
        cmd_run_pipeline(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
