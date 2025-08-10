#!/usr/bin/env python3
"""
Directional Movement Tracking for YOLOv8 Head Counter
Tracks movement directions: up, down, left, right and zones
"""

import cv2
import numpy as np
import math
from typing import List, Tuple, Dict, Optional
from collections import deque
from enum import Enum

class Direction(Enum):
    """Movement directions"""
    UP = "↑ UP"
    DOWN = "↓ DOWN" 
    LEFT = "← LEFT"
    RIGHT = "→ RIGHT"
    UP_LEFT = "↖ UP-LEFT"
    UP_RIGHT = "↗ UP-RIGHT"
    DOWN_LEFT = "↙ DOWN-LEFT"
    DOWN_RIGHT = "↘ DOWN-RIGHT"
    STATIONARY = "● STATIONARY"

class Zone(Enum):
    """Predefined zones for movement analysis"""
    TOP_LEFT = "Top-Left"
    TOP_CENTER = "Top-Center"
    TOP_RIGHT = "Top-Right"
    MIDDLE_LEFT = "Middle-Left"
    MIDDLE_CENTER = "Middle-Center"
    MIDDLE_RIGHT = "Middle-Right"
    BOTTOM_LEFT = "Bottom-Left"
    BOTTOM_CENTER = "Bottom-Center"
    BOTTOM_RIGHT = "Bottom-Right"

class MovementTracker:
    """Tracks movement patterns and directions for each person"""
    
    def __init__(self, history_length: int = 10, movement_threshold: float = 5.0):
        """
        Initialize movement tracker
        
        Args:
            history_length: Number of positions to keep in history
            movement_threshold: Minimum pixel movement to register direction
        """
        self.history_length = history_length
        self.movement_threshold = movement_threshold
        self.track_movements = {}  # track_id -> MovementData
        
    def update_movement(self, track_id: int, position: Tuple[float, float], 
                       frame_width: int, frame_height: int) -> Dict:
        """
        Update movement data for a track
        
        Args:
            track_id: Unique track identifier
            position: Current (x, y) position
            frame_width: Frame width for zone calculation
            frame_height: Frame height for zone calculation
            
        Returns:
            Dictionary with movement information
        """
        if track_id not in self.track_movements:
            self.track_movements[track_id] = {
                'positions': deque(maxlen=self.history_length),
                'directions': deque(maxlen=self.history_length),
                'velocities': deque(maxlen=self.history_length),
                'zones': deque(maxlen=self.history_length),
                'zone_transitions': [],
                'total_distance': 0.0,
                'dominant_direction': Direction.STATIONARY,
                'current_zone': None,
                'previous_zone': None
            }
        
        movement_data = self.track_movements[track_id]
        
        # Add current position
        movement_data['positions'].append(position)
        
        # Calculate current zone
        current_zone = self._get_zone(position, frame_width, frame_height)
        movement_data['zones'].append(current_zone)
        
        # Track zone transitions
        if movement_data['current_zone'] != current_zone:
            if movement_data['current_zone'] is not None:
                transition = {
                    'from': movement_data['current_zone'],
                    'to': current_zone,
                    'position': position
                }
                movement_data['zone_transitions'].append(transition)
            
            movement_data['previous_zone'] = movement_data['current_zone']
            movement_data['current_zone'] = current_zone
        
        # Calculate movement if we have previous positions
        if len(movement_data['positions']) >= 2:
            # Calculate instant direction and velocity
            direction, velocity = self._calculate_movement(
                movement_data['positions'][-2], 
                movement_data['positions'][-1]
            )
            
            movement_data['directions'].append(direction)
            movement_data['velocities'].append(velocity)
            movement_data['total_distance'] += velocity
            
            # Calculate dominant direction over recent history
            movement_data['dominant_direction'] = self._calculate_dominant_direction(
                movement_data['directions']
            )
        
        return {
            'track_id': track_id,
            'current_position': position,
            'instant_direction': movement_data['directions'][-1] if movement_data['directions'] else Direction.STATIONARY,
            'dominant_direction': movement_data['dominant_direction'],
            'instant_velocity': movement_data['velocities'][-1] if movement_data['velocities'] else 0.0,
            'average_velocity': self._calculate_average_velocity(movement_data['velocities']),
            'current_zone': current_zone,
            'previous_zone': movement_data['previous_zone'],
            'zone_transitions': movement_data['zone_transitions'][-5:],  # Last 5 transitions
            'total_distance': movement_data['total_distance'],
            'movement_trail': list(movement_data['positions'])
        }
    
    def _calculate_movement(self, prev_pos: Tuple[float, float], 
                          curr_pos: Tuple[float, float]) -> Tuple[Direction, float]:
        """
        Calculate movement direction and velocity between two positions
        
        Args:
            prev_pos: Previous position (x, y)
            curr_pos: Current position (x, y)
            
        Returns:
            Tuple of (Direction, velocity)
        """
        dx = curr_pos[0] - prev_pos[0]
        dy = curr_pos[1] - prev_pos[1]
        
        # Calculate velocity (distance)
        velocity = math.sqrt(dx**2 + dy**2)
        
        # If movement is too small, consider stationary
        if velocity < self.movement_threshold:
            return Direction.STATIONARY, velocity
        
        # Calculate angle in degrees
        angle = math.degrees(math.atan2(-dy, dx))  # Negative dy for screen coordinates
        
        # Normalize angle to 0-360 degrees
        angle = (angle + 360) % 360
        
        # Determine direction based on angle
        if 337.5 <= angle or angle < 22.5:
            direction = Direction.RIGHT
        elif 22.5 <= angle < 67.5:
            direction = Direction.UP_RIGHT
        elif 67.5 <= angle < 112.5:
            direction = Direction.UP
        elif 112.5 <= angle < 157.5:
            direction = Direction.UP_LEFT
        elif 157.5 <= angle < 202.5:
            direction = Direction.LEFT
        elif 202.5 <= angle < 247.5:
            direction = Direction.DOWN_LEFT
        elif 247.5 <= angle < 292.5:
            direction = Direction.DOWN
        elif 292.5 <= angle < 337.5:
            direction = Direction.DOWN_RIGHT
        else:
            direction = Direction.STATIONARY
        
        return direction, velocity
    
    def _calculate_dominant_direction(self, directions: deque) -> Direction:
        """
        Calculate the dominant direction from recent movement history
        
        Args:
            directions: Deque of recent directions
            
        Returns:
            Dominant direction
        """
        if not directions:
            return Direction.STATIONARY
        
        # Count occurrences of each direction
        direction_counts = {}
        for direction in directions:
            if direction != Direction.STATIONARY:
                direction_counts[direction] = direction_counts.get(direction, 0) + 1
        
        if not direction_counts:
            return Direction.STATIONARY
        
        # Return most frequent direction
        return max(direction_counts, key=direction_counts.get)
    
    def _calculate_average_velocity(self, velocities: deque) -> float:
        """Calculate average velocity from recent history"""
        if not velocities:
            return 0.0
        return sum(velocities) / len(velocities)
    
    def _get_zone(self, position: Tuple[float, float], 
                  frame_width: int, frame_height: int) -> Zone:
        """
        Determine which zone the position is in
        
        Args:
            position: (x, y) coordinates
            frame_width: Width of the frame
            frame_height: Height of the frame
            
        Returns:
            Zone enum value
        """
        x, y = position
        
        # Divide frame into 3x3 grid
        col_width = frame_width / 3
        row_height = frame_height / 3
        
        # Determine column
        if x < col_width:
            col = 0  # Left
        elif x < 2 * col_width:
            col = 1  # Center
        else:
            col = 2  # Right
        
        # Determine row
        if y < row_height:
            row = 0  # Top
        elif y < 2 * row_height:
            row = 1  # Middle
        else:
            row = 2  # Bottom
        
        # Map to zone
        zone_mapping = [
            [Zone.TOP_LEFT, Zone.TOP_CENTER, Zone.TOP_RIGHT],
            [Zone.MIDDLE_LEFT, Zone.MIDDLE_CENTER, Zone.MIDDLE_RIGHT],
            [Zone.BOTTOM_LEFT, Zone.BOTTOM_CENTER, Zone.BOTTOM_RIGHT]
        ]
        
        return zone_mapping[row][col]
    
    def get_zone_statistics(self) -> Dict:
        """
        Get statistics about zone occupancy and transitions
        
        Returns:
            Dictionary with zone statistics
        """
        zone_counts = {}
        transition_counts = {}
        active_tracks_by_zone = {}
        
        for track_id, data in self.track_movements.items():
            # Count current zone occupancy
            current_zone = data['current_zone']
            if current_zone:
                if current_zone not in active_tracks_by_zone:
                    active_tracks_by_zone[current_zone] = []
                active_tracks_by_zone[current_zone].append(track_id)
            
            # Count all zone visits
            for zone in data['zones']:
                zone_counts[zone] = zone_counts.get(zone, 0) + 1
            
            # Count transitions
            for transition in data['zone_transitions']:
                trans_key = f"{transition['from'].value} → {transition['to'].value}"
                transition_counts[trans_key] = transition_counts.get(trans_key, 0) + 1
        
        return {
            'zone_occupancy': {zone.value: len(tracks) for zone, tracks in active_tracks_by_zone.items()},
            'zone_visit_counts': {zone.value: count for zone, count in zone_counts.items()},
            'popular_transitions': dict(sorted(transition_counts.items(), key=lambda x: x[1], reverse=True)[:10]),
            'total_active_tracks': len(self.track_movements),
            'tracks_by_zone': {zone.value: tracks for zone, tracks in active_tracks_by_zone.items()}
        }
    
    def cleanup_inactive_tracks(self, active_track_ids: List[int]):
        """
        Remove tracking data for inactive tracks
        
        Args:
            active_track_ids: List of currently active track IDs
        """
        inactive_tracks = set(self.track_movements.keys()) - set(active_track_ids)
        for track_id in inactive_tracks:
            del self.track_movements[track_id]

class DirectionalVisualizer:
    """Visualizes movement directions and zones on video frames"""
    
    def __init__(self):
        self.colors = {
            Direction.UP: (0, 255, 0),           # Green
            Direction.DOWN: (0, 0, 255),         # Red
            Direction.LEFT: (255, 0, 0),         # Blue
            Direction.RIGHT: (255, 255, 0),      # Cyan
            Direction.UP_LEFT: (128, 255, 128),  # Light Green
            Direction.UP_RIGHT: (128, 255, 255), # Light Cyan
            Direction.DOWN_LEFT: (128, 128, 255), # Light Red
            Direction.DOWN_RIGHT: (255, 128, 255), # Light Magenta
            Direction.STATIONARY: (128, 128, 128) # Gray
        }
        
        self.zone_colors = {
            Zone.TOP_LEFT: (255, 200, 200),
            Zone.TOP_CENTER: (200, 255, 200),
            Zone.TOP_RIGHT: (200, 200, 255),
            Zone.MIDDLE_LEFT: (255, 255, 200),
            Zone.MIDDLE_CENTER: (255, 200, 255),
            Zone.MIDDLE_RIGHT: (200, 255, 255),
            Zone.BOTTOM_LEFT: (255, 150, 150),
            Zone.BOTTOM_CENTER: (150, 255, 150),
            Zone.BOTTOM_RIGHT: (150, 150, 255)
        }
    
    def draw_zone_grid(self, frame: np.ndarray, alpha: float = 0.1) -> np.ndarray:
        """
        Draw zone grid overlay on frame
        
        Args:
            frame: Input frame
            alpha: Transparency of zone overlay
            
        Returns:
            Frame with zone grid
        """
        h, w = frame.shape[:2]
        overlay = frame.copy()
        
        # Draw zone boundaries
        col_width = w // 3
        row_height = h // 3
        
        # Vertical lines
        cv2.line(overlay, (col_width, 0), (col_width, h), (255, 255, 255), 2)
        cv2.line(overlay, (2 * col_width, 0), (2 * col_width, h), (255, 255, 255), 2)
        
        # Horizontal lines
        cv2.line(overlay, (0, row_height), (w, row_height), (255, 255, 255), 2)
        cv2.line(overlay, (0, 2 * row_height), (w, 2 * row_height), (255, 255, 255), 2)
        
        # Add zone labels
        zones = [
            (Zone.TOP_LEFT, col_width//2, row_height//2),
            (Zone.TOP_CENTER, col_width + col_width//2, row_height//2),
            (Zone.TOP_RIGHT, 2*col_width + col_width//2, row_height//2),
            (Zone.MIDDLE_LEFT, col_width//2, row_height + row_height//2),
            (Zone.MIDDLE_CENTER, col_width + col_width//2, row_height + row_height//2),
            (Zone.MIDDLE_RIGHT, 2*col_width + col_width//2, row_height + row_height//2),
            (Zone.BOTTOM_LEFT, col_width//2, 2*row_height + row_height//2),
            (Zone.BOTTOM_CENTER, col_width + col_width//2, 2*row_height + row_height//2),
            (Zone.BOTTOM_RIGHT, 2*col_width + col_width//2, 2*row_height + row_height//2)
        ]
        
        for zone, x, y in zones:
            cv2.putText(overlay, zone.value.replace('-', '\n'), (x-40, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Blend with original frame
        return cv2.addWeighted(frame, 1-alpha, overlay, alpha, 0)
    
    def draw_movement_info(self, frame: np.ndarray, movement_data: Dict, 
                          bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Draw movement information on frame
        
        Args:
            frame: Input frame
            movement_data: Movement data from MovementTracker
            bbox: Bounding box (x1, y1, x2, y2)
            
        Returns:
            Frame with movement info
        """
        x1, y1, x2, y2 = bbox
        
        # Get colors for directions
        instant_color = self.colors.get(movement_data['instant_direction'], (255, 255, 255))
        dominant_color = self.colors.get(movement_data['dominant_direction'], (255, 255, 255))
        
        # Draw movement trail
        trail = movement_data['movement_trail']
        if len(trail) > 1:
            for i in range(1, len(trail)):
                cv2.line(frame, 
                        (int(trail[i-1][0]), int(trail[i-1][1])),
                        (int(trail[i][0]), int(trail[i][1])),
                        instant_color, 2)
        
        # Draw direction arrow
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        self._draw_direction_arrow(frame, (center_x, center_y), 
                                 movement_data['instant_direction'], instant_color)
        
        # Create info text
        info_lines = [
            f"ID: {movement_data['track_id']}",
            f"Dir: {movement_data['instant_direction'].value}",
            f"Dom: {movement_data['dominant_direction'].value}",
            f"Vel: {movement_data['instant_velocity']:.1f}px/f",
            f"Zone: {movement_data['current_zone'].value if movement_data['current_zone'] else 'Unknown'}"
        ]
        
        # Draw info box
        text_y = y1 - 10
        for i, line in enumerate(info_lines):
            y_pos = text_y - (len(info_lines) - i) * 15
            
            # Draw background rectangle for text
            text_size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(frame, (x1, y_pos - 12), (x1 + text_size[0] + 5, y_pos + 3), 
                         (0, 0, 0), -1)
            
            # Draw text
            color = dominant_color if i == 2 else instant_color if i == 1 else (255, 255, 255)
            cv2.putText(frame, line, (x1 + 2, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return frame
    
    def _draw_direction_arrow(self, frame: np.ndarray, center: Tuple[int, int], 
                            direction: Direction, color: Tuple[int, int, int]):
        """
        Draw directional arrow at center point
        
        Args:
            frame: Input frame
            center: Center point (x, y)
            direction: Direction enum
            color: Arrow color
        """
        x, y = center
        arrow_length = 30
        
        # Direction vectors
        direction_vectors = {
            Direction.UP: (0, -arrow_length),
            Direction.DOWN: (0, arrow_length),
            Direction.LEFT: (-arrow_length, 0),
            Direction.RIGHT: (arrow_length, 0),
            Direction.UP_LEFT: (-arrow_length//1.4, -arrow_length//1.4),
            Direction.UP_RIGHT: (arrow_length//1.4, -arrow_length//1.4),
            Direction.DOWN_LEFT: (-arrow_length//1.4, arrow_length//1.4),
            Direction.DOWN_RIGHT: (arrow_length//1.4, arrow_length//1.4),
            Direction.STATIONARY: (0, 0)
        }
        
        if direction == Direction.STATIONARY:
            # Draw circle for stationary
            cv2.circle(frame, (x, y), 8, color, -1)
            return
        
        dx, dy = direction_vectors.get(direction, (0, 0))
        end_x, end_y = x + int(dx), y + int(dy)
        
        # Draw main arrow line
        cv2.arrowedLine(frame, (x, y), (end_x, end_y), color, 3, tipLength=0.3)
    
    def draw_statistics_panel(self, frame: np.ndarray, zone_stats: Dict, 
                            movement_stats: Dict) -> np.ndarray:
        """
        Draw statistics panel showing zone occupancy and movement patterns
        
        Args:
            frame: Input frame
            zone_stats: Zone statistics
            movement_stats: Movement statistics
            
        Returns:
            Frame with statistics panel
        """
        h, w = frame.shape[:2]
        
        # Create statistics panel
        panel_height = 200
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        
        # Zone occupancy
        y_pos = 20
        cv2.putText(panel, "Zone Occupancy:", (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_pos += 25
        for zone, count in zone_stats.get('zone_occupancy', {}).items():
            if count > 0:
                cv2.putText(panel, f"{zone}: {count}", (10, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                y_pos += 15
        
        # Popular transitions
        cv2.putText(panel, "Popular Transitions:", (300, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_pos = 45
        for transition, count in list(zone_stats.get('popular_transitions', {}).items())[:5]:
            cv2.putText(panel, f"{transition}: {count}", (300, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 200, 100), 1)
            y_pos += 15
        
        # Movement summary
        cv2.putText(panel, f"Total Active: {zone_stats.get('total_active_tracks', 0)}", 
                   (600, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)
        
        # Combine with original frame
        result_frame = np.vstack([frame, panel])
        
        return result_frame