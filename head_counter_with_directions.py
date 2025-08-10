#!/usr/bin/env python3
"""
Enhanced YOLOv8 Head Counter with Directional Movement Tracking
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import time
from utils import calculate_fps
from directional_tracking import MovementTracker, DirectionalVisualizer, Direction, Zone

class EnhancedHeadCounter:
    def __init__(self, model_path='yolov8n.pt', conf_threshold=0.5, 
                 show_directions=True, show_zones=True, show_trails=True):
        """
        Initialize the Enhanced Head Counter with directional tracking
        
        Args:
            model_path (str): Path to YOLOv8 model
            conf_threshold (float): Confidence threshold for detections
            show_directions (bool): Show movement directions
            show_zones (bool): Show zone grid
            show_trails (bool): Show movement trails
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        # Person class ID in COCO dataset
        self.person_class_id = 0
        
        # Tracking variables
        self.track_history = defaultdict(lambda: deque(maxlen=30))
        self.head_count = 0
        self.total_heads_detected = set()
        
        # Directional tracking
        self.movement_tracker = MovementTracker(history_length=15, movement_threshold=3.0)
        self.visualizer = DirectionalVisualizer()
        
        # Display options
        self.show_directions = show_directions
        self.show_zones = show_zones
        self.show_trails = show_trails
        
        # FPS calculation
        self.fps_counter = deque(maxlen=30)
        self.frame_count = 0
        
        # Video writer
        self.video_writer = None
        
        # Movement statistics
        self.direction_counts = defaultdict(int)
        self.zone_transition_counts = defaultdict(int)
        
    def detect_heads(self, frame):
        """
        Detect heads/people in frame using YOLOv8
        
        Args:
            frame: Input frame
            
        Returns:
            detections: List of detection results
        """
        # Run YOLOv8 inference
        results = self.model.track(
            frame,
            classes=[self.person_class_id],  # Only detect persons
            conf=self.conf_threshold,
            persist=True,
            verbose=False
        )
        
        return results
    
    def count_and_track_heads(self, results, frame):
        """
        Count heads and track their movements
        
        Args:
            results: YOLOv8 detection results
            frame: Current frame
            
        Returns:
            frame: Annotated frame
            current_count: Current head count
            movement_data: Dictionary of movement data for all tracks
        """
        current_count = 0
        movement_data = {}
        h, w = frame.shape[:2]
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            # Get detection data
            boxes = results[0].boxes.xywh.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            current_count = len(boxes)
            active_track_ids = []
            
            # Process each detection
            for box, track_id, conf in zip(boxes, track_ids, confidences):
                x, y, w_box, h_box = box
                active_track_ids.append(track_id)
                
                # Update movement tracking
                movement_info = self.movement_tracker.update_movement(
                    track_id, (x, y), w, h
                )
                movement_data[track_id] = movement_info
                
                # Update statistics
                instant_dir = movement_info['instant_direction']
                if instant_dir != Direction.STATIONARY:
                    self.direction_counts[instant_dir] += 1
                
                # Track zone transitions
                if movement_info['zone_transitions']:
                    latest_transition = movement_info['zone_transitions'][-1]
                    transition_key = f"{latest_transition['from'].value} → {latest_transition['to'].value}"
                    self.zone_transition_counts[transition_key] += 1
                
                # Add to tracking history
                self.track_history[track_id].append((int(x), int(y)))
                
                # Add to total detected heads set
                self.total_heads_detected.add(track_id)
                
                # Convert to corner coordinates for visualization
                x1, y1 = int(x - w_box/2), int(y - h_box/2)
                x2, y2 = int(x + w_box/2), int(y + h_box/2)
                
                # Draw bounding box
                bbox_color = self.visualizer.colors.get(
                    movement_info['instant_direction'], (0, 255, 0)
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
                
                # Draw movement information if enabled
                if self.show_directions:
                    frame = self.visualizer.draw_movement_info(
                        frame, movement_info, (x1, y1, x2, y2)
                    )
                
                # Draw basic info if directions are disabled
                else:
                    label = f'Head {track_id}: {conf:.2f}'
                    cv2.putText(frame, label, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, bbox_color, 2)
            
            # Cleanup inactive tracks
            self.movement_tracker.cleanup_inactive_tracks(active_track_ids)
        
        return frame, current_count, movement_data
    
    def add_enhanced_info_overlay(self, frame, current_count, fps, movement_data):
        """
        Add enhanced information overlay with movement statistics
        
        Args:
            frame: Input frame
            current_count: Current head count
            fps: Current FPS
            movement_data: Movement data for all tracks
            
        Returns:
            frame: Frame with enhanced overlay
        """
        h, w = frame.shape[:2]
        
        # Get zone statistics
        zone_stats = self.movement_tracker.get_zone_statistics()
        
        # Calculate movement statistics
        direction_summary = self._calculate_direction_summary(movement_data)
        
        # Create enhanced info panel
        panel_height = 250 if self.show_directions else 150
        info_panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        
        # Basic counts
        cv2.putText(info_panel, f'Current Heads: {current_count}', (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(info_panel, f'Total Unique: {len(self.total_heads_detected)}', (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(info_panel, f'FPS: {fps:.1f}', (10, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        
        if self.show_directions:
            # Movement summary
            cv2.putText(info_panel, 'Current Movements:', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos = 130
            for direction, count in direction_summary.items():
                if count > 0:
                    color = self.visualizer.colors.get(direction, (255, 255, 255))
                    cv2.putText(info_panel, f'{direction.value}: {count}', (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    y_pos += 20
            
            # Zone occupancy
            cv2.putText(info_panel, 'Zone Occupancy:', (300, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos = 130
            for zone, count in zone_stats.get('zone_occupancy', {}).items():
                if count > 0:
                    cv2.putText(info_panel, f'{zone}: {count}', (300, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                    y_pos += 20
            
            # Popular transitions
            cv2.putText(info_panel, 'Popular Paths:', (550, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            y_pos = 130
            popular_transitions = list(zone_stats.get('popular_transitions', {}).items())[:3]
            for transition, count in popular_transitions:
                cv2.putText(info_panel, f'{transition}: {count}', (550, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 200, 100), 1)
                y_pos += 20
        
        # Control instructions
        instructions = [
            'Controls: ESC=Exit, R=Reset, D=Toggle Directions, Z=Toggle Zones, T=Toggle Trails'
        ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(info_panel, instruction, (10, panel_height - 20 + i * 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Combine frame with info panel
        result_frame = np.vstack([frame, info_panel])
        
        return result_frame
    
    def _calculate_direction_summary(self, movement_data):
        """Calculate summary of current movement directions"""
        direction_summary = defaultdict(int)
        
        for track_data in movement_data.values():
            instant_direction = track_data['instant_direction']
            direction_summary[instant_direction] += 1
        
        return direction_summary
    
    def process_video(self, source=0, save_output=False, output_path='output.mp4', show_results=True):
        """
        Process video stream for enhanced head counting with directional tracking
        
        Args:
            source: Video source (0 for webcam, path for video file)
            save_output: Whether to save output video
            output_path: Path for output video
            show_results: Whether to display results
        """
        # Open video source
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise ValueError(f"Error opening video source: {source}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video properties: {width}x{height} @ {fps} FPS")
        print(f"Enhanced features: Directions={self.show_directions}, Zones={self.show_zones}, Trails={self.show_trails}")
        
        # Setup video writer if saving
        if save_output:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_height = height + 250 if self.show_directions else height + 150
            self.video_writer = cv2.VideoWriter(
                output_path, fourcc, fps, (width, output_height)
            )
            print(f"Saving output to: {output_path}")
        
        print("Starting enhanced head counting... Press ESC to exit")
        print("Keys: D=Toggle Directions, Z=Toggle Zones, T=Toggle Trails, R=Reset")
        
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("End of video stream")
                break
            
            # Draw zone grid if enabled
            if self.show_zones:
                frame = self.visualizer.draw_zone_grid(frame, alpha=0.1)
            
            # Detect heads
            results = self.detect_heads(frame)
            
            # Count heads and track movements
            annotated_frame, current_count, movement_data = self.count_and_track_heads(results, frame)
            
            # Calculate FPS
            fps_current = calculate_fps(self.fps_counter, start_time)
            
            # Add enhanced information overlay
            final_frame = self.add_enhanced_info_overlay(
                annotated_frame, current_count, fps_current, movement_data
            )
            
            # Save frame if required
            if save_output and self.video_writer:
                self.video_writer.write(final_frame)
            
            # Display results
            if show_results:
                cv2.imshow('Enhanced YOLOv8 Head Counter with Directions', final_frame)
                
                # Check for key presses
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC key
                    break
                elif key == ord('r') or key == ord('R'):  # Reset counter
                    self.total_heads_detected.clear()
                    self.track_history.clear()
                    self.movement_tracker = MovementTracker(history_length=15, movement_threshold=3.0)
                    self.direction_counts.clear()
                    self.zone_transition_counts.clear()
                    print("Counter and tracking data reset")
                elif key == ord('d') or key == ord('D'):  # Toggle directions
                    self.show_directions = not self.show_directions
                    print(f"Directions display: {'ON' if self.show_directions else 'OFF'}")
                elif key == ord('z') or key == ord('Z'):  # Toggle zones
                    self.show_zones = not self.show_zones
                    print(f"Zone grid display: {'ON' if self.show_zones else 'OFF'}")
                elif key == ord('t') or key == ord('T'):  # Toggle trails
                    self.show_trails = not self.show_trails
                    print(f"Movement trails: {'ON' if self.show_trails else 'OFF'}")
                elif key == ord('s') or key == ord('S'):  # Save statistics
                    self._save_movement_statistics()
                    print("Movement statistics saved")
            
            self.frame_count += 1
            
            # Print periodic updates
            if self.frame_count % 100 == 0:
                print(f"Processed {self.frame_count} frames")
                print(f"Current: {current_count}, Total unique: {len(self.total_heads_detected)}")
                if self.show_directions:
                    self._print_movement_summary(movement_data)
        
        # Cleanup
        cap.release()
        if show_results:
            cv2.destroyAllWindows()
        
        # Print final statistics
        self._print_final_statistics()
    
    def _print_movement_summary(self, movement_data):
        """Print current movement summary"""
        direction_summary = self._calculate_direction_summary(movement_data)
        zone_stats = self.movement_tracker.get_zone_statistics()
        
        print("Current Movement Summary:")
        for direction, count in direction_summary.items():
            if count > 0:
                print(f"  {direction.value}: {count}")
        
        print("Zone Occupancy:")
        for zone, count in zone_stats.get('zone_occupancy', {}).items():
            if count > 0:
                print(f"  {zone}: {count}")
    
    def _print_final_statistics(self):
        """Print final statistics"""
        print(f"\n{'='*60}")
        print("ENHANCED HEAD COUNTER - FINAL STATISTICS")
        print(f"{'='*60}")
        
        print(f"Total frames processed: {self.frame_count}")
        print(f"Total unique heads detected: {len(self.total_heads_detected)}")
        
        if self.show_directions:
            print(f"\nMovement Direction Statistics:")
            total_movements = sum(self.direction_counts.values())
            for direction, count in sorted(self.direction_counts.items(), 
                                         key=lambda x: x[1], reverse=True):
                percentage = (count / total_movements * 100) if total_movements > 0 else 0
                print(f"  {direction.value}: {count} ({percentage:.1f}%)")
            
            print(f"\nPopular Zone Transitions:")
            for transition, count in sorted(self.zone_transition_counts.items(), 
                                          key=lambda x: x[1], reverse=True)[:10]:
                print(f"  {transition}: {count}")
        
        zone_stats = self.movement_tracker.get_zone_statistics()
        print(f"\nZone Visit Statistics:")
        for zone, count in sorted(zone_stats.get('zone_visit_counts', {}).items(), 
                                key=lambda x: x[1], reverse=True):
            print(f"  {zone}: {count}")
    
    def _save_movement_statistics(self):
        """Save movement statistics to file"""
        import json
        from datetime import datetime
        
        zone_stats = self.movement_tracker.get_zone_statistics()
        
        statistics = {
            'timestamp': datetime.now().isoformat(),
            'total_frames': self.frame_count,
            'total_unique_heads': len(self.total_heads_detected),
            'direction_counts': {str(k): v for k, v in self.direction_counts.items()},
            'zone_transition_counts': dict(self.zone_transition_counts),
            'zone_statistics': zone_stats
        }
        
        filename = f"movement_statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump(statistics, f, indent=2, default=str)
        
        print(f"Statistics saved to: {filename}")
    
    def cleanup(self):
        """Clean up resources"""
        if self.video_writer:
            self.video_writer.release()
        cv2.destroyAllWindows()

# Example usage and demonstration
def demo_directional_tracking():
    """Demonstrate the directional tracking capabilities"""
    print("Enhanced YOLOv8 Head Counter with Directional Tracking")
    print("=" * 55)
    
    # Initialize enhanced counter
    counter = EnhancedHeadCounter(
        model_path='yolov8n.pt',
        conf_threshold=0.5,
        show_directions=True,
        show_zones=True,
        show_trails=True
    )
    
    print("Features enabled:")
    print("✓ Real-time head detection and counting")
    print("✓ Movement direction tracking (8 directions)")
    print("✓ Zone-based analysis (3x3 grid)")
    print("✓ Movement trails visualization")
    print("✓ Zone transition tracking")
    print("✓ Statistical analysis and reporting")
    
    return counter

if __name__ == "__main__":
    # Create enhanced counter instance
    counter = demo_directional_tracking()
    
    try:
        # Process webcam by default
        counter.process_video(
            source=0,
            save_output=False,
            show_results=True
        )
    except KeyboardInterrupt:
        print("\nProcess interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        counter.cleanup()