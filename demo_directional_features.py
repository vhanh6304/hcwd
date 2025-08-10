#!/usr/bin/env python3
"""
Demonstration script for Enhanced YOLOv8 Head Counter Directional Features
"""

import cv2
import numpy as np
import time
from head_counter_with_directions import EnhancedHeadCounter
from directional_tracking import Direction, Zone

def create_demo_video():
    """Create a simple demo video with moving rectangles to test directional tracking"""
    
    # Video properties
    width, height = 640, 480
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('demo_movement.mp4', fourcc, fps, (width, height))
    
    print("Creating demo video with simulated movement...")
    
    for frame_num in range(total_frames):
        # Create blank frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Add background pattern
        cv2.rectangle(frame, (0, 0), (width, height), (20, 20, 20), -1)
        
        # Simulate multiple moving objects
        t = frame_num / fps  # Time in seconds
        
        # Object 1: Moving right
        x1 = int(50 + t * 50) % (width - 100)
        y1 = 100
        cv2.rectangle(frame, (x1, y1), (x1 + 60, y1 + 80), (0, 255, 0), -1)
        cv2.putText(frame, 'Person 1', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Object 2: Moving in circle
        center_x, center_y = width // 2, height // 2
        radius = 100
        angle = t * 2  # 2 radians per second
        x2 = int(center_x + radius * np.cos(angle))
        y2 = int(center_y + radius * np.sin(angle))
        cv2.rectangle(frame, (x2 - 30, y2 - 40), (x2 + 30, y2 + 40), (255, 0, 0), -1)
        cv2.putText(frame, 'Person 2', (x2 - 30, y2 - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Object 3: Moving diagonally
        x3 = int(100 + t * 40) % (width - 100)
        y3 = int(50 + t * 30) % (height - 100)
        cv2.rectangle(frame, (x3, y3), (x3 + 50, y3 + 70), (0, 0, 255), -1)
        cv2.putText(frame, 'Person 3', (x3, y3 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Object 4: Stationary for first half, then moving up
        x4 = 400
        if t < 5:
            y4 = 200  # Stationary
        else:
            y4 = int(200 - (t - 5) * 40)  # Moving up
        
        if y4 > 0:
            cv2.rectangle(frame, (x4, y4), (x4 + 55, y4 + 75), (255, 255, 0), -1)
            cv2.putText(frame, 'Person 4', (x4, y4 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Add frame info
        cv2.putText(frame, f'Demo Frame: {frame_num}/{total_frames}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Time: {t:.1f}s', (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
        
        # Show progress
        if frame_num % 30 == 0:
            print(f"Progress: {frame_num/total_frames*100:.1f}%")
    
    out.release()
    print("Demo video created: demo_movement.mp4")

def run_directional_demo():
    """Run the directional tracking demo"""
    
    print("🎯 Enhanced YOLOv8 Head Counter - Directional Tracking Demo")
    print("=" * 60)
    
    # Display feature overview
    print("\n🌟 ENHANCED FEATURES:")
    print("✓ 8-Direction Movement Tracking (↑↓←→↖↗↙↘)")
    print("✓ Zone-Based Analysis (3x3 Grid)")
    print("✓ Movement Trail Visualization")
    print("✓ Real-Time Statistics")
    print("✓ Zone Transition Tracking")
    print("✓ Velocity Analysis")
    
    print("\n🎨 VISUAL FEATURES:")
    print("• Color-coded direction arrows")
    print("• Semi-transparent zone grid")
    print("• Movement trails with history")
    print("• Enhanced information panel")
    print("• Zone occupancy display")
    
    print("\n⌨️  INTERACTIVE CONTROLS:")
    print("• ESC: Exit application")
    print("• R: Reset all tracking data")
    print("• D: Toggle direction display")
    print("• Z: Toggle zone grid")
    print("• T: Toggle movement trails")
    print("• S: Save movement statistics")
    
    print("\n" + "=" * 60)
    
    # Ask user for demo preference
    print("\n📹 DEMO OPTIONS:")
    print("1. Webcam demo (live tracking)")
    print("2. Create and process demo video")
    print("3. Process existing video file")
    
    choice = input("\nSelect option (1-3) or press Enter for webcam: ").strip()
    
    if choice == "2":
        # Create demo video first
        create_demo_video()
        source = "demo_movement.mp4"
        print(f"\n🎬 Processing demo video: {source}")
    elif choice == "3":
        source = input("Enter video file path: ").strip()
        if not source:
            source = 0
    else:
        source = 0
        print("\n📷 Starting webcam demo...")
    
    # Initialize enhanced counter with all features enabled
    print("\n🚀 Initializing Enhanced Head Counter...")
    counter = EnhancedHeadCounter(
        model_path='yolov8n.pt',  # Fast model for demo
        conf_threshold=0.5,
        show_directions=True,
        show_zones=True,
        show_trails=True
    )
    
    # Configure for demo
    counter.movement_tracker.movement_threshold = 2.0  # Sensitive movement detection
    counter.movement_tracker.history_length = 20      # Longer history for smooth trails
    
    print("✅ Initialization complete!")
    print("\n🎯 STARTING DIRECTIONAL TRACKING DEMO...")
    print("Watch for:")
    print("• Direction arrows on detected people")
    print("• Color-coded movement trails")
    print("• Zone grid overlay")
    print("• Real-time statistics panel")
    
    try:
        # Start processing
        counter.process_video(
            source=source,
            save_output=False,
            show_results=True
        )
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        print("This might be due to:")
        print("• Camera not available")
        print("• Missing video file")
        print("• Insufficient system resources")
    finally:
        counter.cleanup()
        print("\n🧹 Demo cleanup completed")

def show_direction_mapping():
    """Show the direction mapping system"""
    print("\n🧭 DIRECTION MAPPING SYSTEM:")
    print("=" * 40)
    
    directions = [
        ("↖ UP-LEFT", "315°-45°", "Light Green"),
        ("↑ UP", "45°-135°", "Green"),
        ("↗ UP-RIGHT", "135°-225°", "Light Cyan"),
        ("→ RIGHT", "225°-315°", "Cyan"),
        ("↘ DOWN-RIGHT", "315°-45°", "Light Magenta"),
        ("↓ DOWN", "45°-135°", "Red"),
        ("↙ DOWN-LEFT", "135°-225°", "Light Red"),
        ("← LEFT", "225°-315°", "Blue"),
        ("● STATIONARY", "< threshold", "Gray")
    ]
    
    for direction, angle, color in directions:
        print(f"{direction:12} | {angle:10} | {color}")

def show_zone_system():
    """Show the zone system layout"""
    print("\n🏢 ZONE SYSTEM (3x3 Grid):")
    print("=" * 40)
    print("┌─────────────┬─────────────┬─────────────┐")
    print("│   Zone 1    │   Zone 2    │   Zone 3    │")
    print("│  Top-Left   │ Top-Center  │ Top-Right   │")
    print("├─────────────┼─────────────┼─────────────┤")
    print("│   Zone 4    │   Zone 5    │   Zone 6    │")
    print("│ Middle-Left │Middle-Center│Middle-Right │")
    print("├─────────────┼─────────────┼─────────────┤")
    print("│   Zone 7    │   Zone 8    │   Zone 9    │")
    print("│ Bottom-Left │Bottom-Center│Bottom-Right │")
    print("└─────────────┴─────────────┴─────────────┘")
    
    print("\n📊 ZONE ANALYTICS:")
    print("• Real-time occupancy count per zone")
    print("• Zone transition tracking (e.g., Zone 1 → Zone 5)")
    print("• Popular path identification")
    print("• Dwell time analysis")

def performance_tips():
    """Show performance optimization tips"""
    print("\n⚡ PERFORMANCE TIPS:")
    print("=" * 30)
    
    print("\n🚀 For Real-Time Performance:")
    print("• Use yolov8n.pt (fastest model)")
    print("• Increase movement_threshold to 4-5")
    print("• Reduce history_length to 10-15")
    print("• Disable trails if not needed")
    
    print("\n🎯 For Maximum Accuracy:")
    print("• Use yolov8m.pt or yolov8l.pt")
    print("• Lower movement_threshold to 2-3")
    print("• Increase history_length to 20-25")
    print("• Enable all visualization features")
    
    print("\n💻 System Requirements:")
    print("• CPU: Intel i5/AMD Ryzen 5 or better")
    print("• RAM: 8GB minimum, 16GB recommended")
    print("• GPU: Optional but recommended (NVIDIA GTX 1060+)")
    print("• Storage: 2GB free space for models and output")

if __name__ == "__main__":
    # Show comprehensive demo information
    show_direction_mapping()
    show_zone_system()
    performance_tips()
    
    # Run the actual demo
    run_directional_demo()