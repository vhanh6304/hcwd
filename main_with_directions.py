#!/usr/bin/env python3
"""
Enhanced YOLOv8 Head Counter - Main Application with Directional Tracking
"""

import argparse
import cv2
import sys
from pathlib import Path
from head_counter_with_directions import EnhancedHeadCounter

def main():
    parser = argparse.ArgumentParser(
        description='Enhanced YOLOv8 Head Counter with Directional Movement Tracking',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Features:
  • Real-time head detection and counting
  • Movement direction tracking (Up, Down, Left, Right, Diagonals)
  • Zone-based analysis with 3x3 grid
  • Movement trail visualization
  • Zone transition tracking
  • Statistical analysis and reporting

Controls (during runtime):
  ESC     - Exit application
  R       - Reset counter and tracking data
  D       - Toggle direction display
  Z       - Toggle zone grid
  T       - Toggle movement trails
  S       - Save movement statistics

Examples:
  python main_with_directions.py                                    # Webcam with all features
  python main_with_directions.py --source video.mp4 --save         # Process video file
  python main_with_directions.py --no-directions --no-zones        # Minimal display
  python main_with_directions.py --model yolov8m.pt --conf 0.6     # High accuracy mode
        """
    )
    
    # Source and model arguments
    parser.add_argument('--source', type=str, default='0', 
                       help='Source: 0 for webcam, path to video file, or RTSP URL')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='YOLOv8 model path (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)')
    parser.add_argument('--conf', type=float, default=0.5,
                       help='Confidence threshold (0-1)')
    
    # Output arguments
    parser.add_argument('--save', action='store_true',
                       help='Save output video')
    parser.add_argument('--output', type=str, default='output/enhanced_head_count_output.mp4',
                       help='Output video path')
    parser.add_argument('--no-display', action='store_true',
                       help='Run without display (headless mode)')
    
    # Feature control arguments
    parser.add_argument('--no-directions', action='store_true',
                       help='Disable direction tracking display')
    parser.add_argument('--no-zones', action='store_true',
                       help='Disable zone grid display')
    parser.add_argument('--no-trails', action='store_true',
                       help='Disable movement trails')
    parser.add_argument('--movement-threshold', type=float, default=3.0,
                       help='Minimum pixel movement to register direction (default: 3.0)')
    parser.add_argument('--history-length', type=int, default=15,
                       help='Number of positions to keep in movement history (default: 15)')
    
    # Advanced arguments
    parser.add_argument('--save-stats', action='store_true',
                       help='Automatically save statistics on exit')
    parser.add_argument('--stats-interval', type=int, default=100,
                       help='Frames between statistics updates (default: 100)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    # Initialize enhanced head counter
    counter = EnhancedHeadCounter(
        model_path=args.model,
        conf_threshold=args.conf,
        show_directions=not args.no_directions,
        show_zones=not args.no_zones,
        show_trails=not args.no_trails
    )
    
    # Configure movement tracker parameters
    counter.movement_tracker.movement_threshold = args.movement_threshold
    counter.movement_tracker.history_length = args.history_length
    
    # Process source
    if args.source == '0':
        source = 0  # Webcam
    elif args.source.isdigit():
        source = int(args.source)  # Camera index
    else:
        source = args.source  # Video file or RTSP URL
    
    # Display configuration summary
    print("Enhanced YOLOv8 Head Counter Configuration:")
    print("=" * 50)
    print(f"Model: {args.model}")
    print(f"Confidence threshold: {args.conf}")
    print(f"Source: {source}")
    print(f"Features enabled:")
    print(f"  • Direction tracking: {not args.no_directions}")
    print(f"  • Zone grid: {not args.no_zones}")
    print(f"  • Movement trails: {not args.no_trails}")
    print(f"  • Save output: {args.save}")
    print(f"Movement parameters:")
    print(f"  • Movement threshold: {args.movement_threshold} pixels")
    print(f"  • History length: {args.history_length} frames")
    print()
    
    try:
        counter.process_video(
            source=source,
            save_output=args.save,
            output_path=args.output,
            show_results=not args.no_display
        )
        
        # Save statistics if requested
        if args.save_stats:
            counter._save_movement_statistics()
            
    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        raise
    finally:
        counter.cleanup()

def quick_start_examples():
    """Show quick start examples"""
    print("\nQuick Start Examples:")
    print("=" * 50)
    print("1. Basic webcam with all features:")
    print("   python main_with_directions.py")
    print()
    print("2. Process video file with high accuracy:")
    print("   python main_with_directions.py --source video.mp4 --model yolov8m.pt --save")
    print()
    print("3. RTSP camera with minimal display:")
    print("   python main_with_directions.py --source rtsp://camera_ip:port --no-zones")
    print()
    print("4. Batch processing (headless):")
    print("   python main_with_directions.py --source video.mp4 --save --no-display --save-stats")
    print()
    print("5. Fine-tuned sensitivity:")
    print("   python main_with_directions.py --movement-threshold 5.0 --history-length 20")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Show help and examples if no arguments provided
        print("Enhanced YOLOv8 Head Counter with Directional Tracking")
        print("=" * 55)
        print()
        quick_start_examples()
        print()
        print("For full help: python main_with_directions.py --help")
        print("To start with webcam: python main_with_directions.py")
        print()
        
        response = input("Start with webcam now? [y/N]: ").lower().strip()
        if response in ['y', 'yes']:
            # Run with default settings
            counter = EnhancedHeadCounter()
            try:
                counter.process_video()
            except KeyboardInterrupt:
                print("\nExiting...")
            finally:
                counter.cleanup()
        else:
            print("Exiting. Use --help for more options.")
    else:
        main()