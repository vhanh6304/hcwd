#!/usr/bin/env python3
"""
Configuration settings for Enhanced YOLOv8 Head Counter with Directional Tracking
"""

# Directional Tracking Configuration
DIRECTIONAL_CONFIG = {
    'movement_threshold': 3.0,      # Minimum pixel movement to register direction
    'history_length': 15,           # Number of positions to keep in movement history
    'direction_smoothing': True,    # Apply smoothing to direction calculations
    'velocity_smoothing': True,     # Apply smoothing to velocity calculations
    'min_track_length': 3,          # Minimum track length before showing directions
}

# Zone Configuration
ZONE_CONFIG = {
    'grid_size': (3, 3),           # Zone grid dimensions (rows, columns)
    'show_zone_labels': True,       # Show zone labels on grid
    'zone_opacity': 0.1,            # Transparency of zone overlay
    'zone_border_thickness': 2,     # Thickness of zone border lines
    'custom_zones': None,           # Custom zone definitions (None for default grid)
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'show_direction_arrows': True,     # Show direction arrows on objects
    'show_movement_trails': True,      # Show movement trails
    'show_velocity_info': True,        # Show velocity information
    'show_zone_transitions': True,     # Show zone transition info
    'trail_length': 30,                # Maximum trail length
    'trail_thickness': 2,              # Thickness of trail lines
    'arrow_size': 30,                  # Size of direction arrows
    'info_box_background': True,       # Show background for info text
}

# Direction Colors (BGR format for OpenCV)
DIRECTION_COLORS = {
    'UP': (0, 255, 0),              # Green
    'DOWN': (0, 0, 255),            # Red
    'LEFT': (255, 0, 0),            # Blue
    'RIGHT': (255, 255, 0),         # Cyan
    'UP_LEFT': (128, 255, 128),     # Light Green
    'UP_RIGHT': (128, 255, 255),    # Light Cyan
    'DOWN_LEFT': (128, 128, 255),   # Light Red
    'DOWN_RIGHT': (255, 128, 255),  # Light Magenta
    'STATIONARY': (128, 128, 128),  # Gray
}

# Zone Colors (BGR format for OpenCV)
ZONE_COLORS = {
    'TOP_LEFT': (255, 200, 200),
    'TOP_CENTER': (200, 255, 200),
    'TOP_RIGHT': (200, 200, 255),
    'MIDDLE_LEFT': (255, 255, 200),
    'MIDDLE_CENTER': (255, 200, 255),
    'MIDDLE_RIGHT': (200, 255, 255),
    'BOTTOM_LEFT': (255, 150, 150),
    'BOTTOM_CENTER': (150, 255, 150),
    'BOTTOM_RIGHT': (150, 150, 255),
}

# Statistics Configuration
STATISTICS_CONFIG = {
    'save_interval': 1000,          # Save statistics every N frames
    'log_movements': True,          # Log individual movements
    'log_zone_changes': True,       # Log zone transitions
    'export_format': 'json',        # Export format: 'json', 'csv', 'txt'
    'include_timestamps': True,     # Include timestamps in logs
    'detailed_stats': True,         # Include detailed movement statistics
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    'max_tracks': 100,              # Maximum number of simultaneous tracks
    'cleanup_interval': 50,         # Clean up inactive tracks every N frames
    'memory_limit_mb': 500,         # Maximum memory usage in MB
    'fps_target': 30,               # Target FPS for processing
    'skip_frames': 0,               # Skip every N frames (0 = process all)
}

# Advanced Movement Analysis
MOVEMENT_ANALYSIS_CONFIG = {
    'detect_loitering': True,       # Detect people staying in same area
    'loitering_threshold': 100,     # Frames to consider loitering
    'detect_speed_changes': True,   # Detect sudden speed changes
    'speed_change_threshold': 2.0,  # Multiplier for speed change detection
    'detect_direction_changes': True, # Detect sudden direction changes
    'direction_change_threshold': 45, # Degrees for direction change detection
    'detect_crowd_formation': True, # Detect when people group together
    'crowd_distance_threshold': 50, # Pixel distance for crowd detection
}

# Alert Configuration
ALERT_CONFIG = {
    'enable_alerts': False,         # Enable alert system
    'alert_on_crowd': True,         # Alert on crowd formation
    'alert_on_loitering': True,     # Alert on loitering detection
    'alert_on_wrong_direction': False, # Alert on wrong direction movement
    'alert_sound': False,           # Play sound alerts
    'alert_log_file': 'alerts.log', # File to log alerts
    'max_alerts_per_minute': 10,    # Limit alerts to prevent spam
}

# Counting Line Configuration
COUNTING_LINES_CONFIG = {
    'enable_counting_lines': False,  # Enable virtual counting lines
    'horizontal_lines': [],          # List of Y coordinates for horizontal lines
    'vertical_lines': [],            # List of X coordinates for vertical lines
    'line_thickness': 3,             # Thickness of counting lines
    'line_color': (0, 255, 255),     # Color of counting lines (yellow)
    'count_bidirectional': True,     # Count in both directions
    'show_line_counts': True,        # Show counts near lines
}

# Export Configuration
EXPORT_CONFIG = {
    'export_movement_data': True,    # Export detailed movement data
    'export_zone_data': True,        # Export zone statistics
    'export_heatmaps': False,        # Export movement heatmaps
    'export_trajectories': False,    # Export complete trajectories
    'data_format': 'json',           # Format: 'json', 'csv', 'pickle'
    'compress_exports': True,        # Compress exported files
    'export_directory': 'exports',   # Directory for exported data
}

# UI Configuration
UI_CONFIG = {
    'window_title': 'Enhanced YOLOv8 Head Counter',
    'info_panel_height': 250,       # Height of information panel
    'font_scale': 0.6,               # Font scale for text
    'font_thickness': 1,             # Font thickness
    'show_fps': True,                # Show FPS counter
    'show_frame_count': True,        # Show frame counter
    'show_detection_count': True,    # Show detection count
    'show_total_count': True,        # Show total unique count
    'color_scheme': 'default',       # Color scheme: 'default', 'dark', 'high_contrast'
}

# Keyboard Shortcuts
KEYBOARD_SHORTCUTS = {
    'exit': [27],                    # ESC
    'reset': [ord('r'), ord('R')],   # R
    'toggle_directions': [ord('d'), ord('D')], # D
    'toggle_zones': [ord('z'), ord('Z')],      # Z
    'toggle_trails': [ord('t'), ord('T')],     # T
    'save_stats': [ord('s'), ord('S')],        # S
    'toggle_info': [ord('i'), ord('I')],       # I
    'screenshot': [ord('c'), ord('C')],        # C
    'pause': [ord(' ')],             # Space
}

# Preset Configurations
PRESETS = {
    'minimal': {
        'show_directions': False,
        'show_zones': False,
        'show_trails': False,
        'movement_threshold': 5.0,
        'history_length': 5,
    },
    'standard': {
        'show_directions': True,
        'show_zones': True,
        'show_trails': True,
        'movement_threshold': 3.0,
        'history_length': 15,
    },
    'detailed': {
        'show_directions': True,
        'show_zones': True,
        'show_trails': True,
        'movement_threshold': 2.0,
        'history_length': 25,
        'detailed_stats': True,
        'log_movements': True,
    },
    'performance': {
        'show_directions': True,
        'show_zones': False,
        'show_trails': False,
        'movement_threshold': 4.0,
        'history_length': 10,
        'skip_frames': 1,
    }
}

def get_preset_config(preset_name):
    """
    Get configuration for a specific preset
    
    Args:
        preset_name: Name of the preset ('minimal', 'standard', 'detailed', 'performance')
    
    Returns:
        Dictionary with preset configuration
    """
    return PRESETS.get(preset_name, PRESETS['standard'])

def validate_config():
    """Validate configuration settings"""
    errors = []
    
    # Validate thresholds
    if DIRECTIONAL_CONFIG['movement_threshold'] < 0:
        errors.append("movement_threshold must be >= 0")
    
    if DIRECTIONAL_CONFIG['history_length'] < 1:
        errors.append("history_length must be >= 1")
    
    # Validate zone configuration
    if ZONE_CONFIG['grid_size'][0] < 1 or ZONE_CONFIG['grid_size'][1] < 1:
        errors.append("grid_size dimensions must be >= 1")
    
    # Validate performance settings
    if PERFORMANCE_CONFIG['max_tracks'] < 1:
        errors.append("max_tracks must be >= 1")
    
    if PERFORMANCE_CONFIG['fps_target'] < 1:
        errors.append("fps_target must be >= 1")
    
    # Validate visualization settings
    if VISUALIZATION_CONFIG['trail_length'] < 1:
        errors.append("trail_length must be >= 1")
    
    if VISUALIZATION_CONFIG['arrow_size'] < 5:
        errors.append("arrow_size must be >= 5")
    
    return errors

def apply_preset(config_name):
    """
    Apply a preset configuration
    
    Args:
        config_name: Name of the preset to apply
    
    Returns:
        Updated configuration dictionary
    """
    preset = get_preset_config(config_name)
    
    # Update relevant configuration sections
    for key, value in preset.items():
        if key in DIRECTIONAL_CONFIG:
            DIRECTIONAL_CONFIG[key] = value
        elif key in VISUALIZATION_CONFIG:
            VISUALIZATION_CONFIG[key] = value
        elif key in STATISTICS_CONFIG:
            STATISTICS_CONFIG[key] = value
        elif key in PERFORMANCE_CONFIG:
            PERFORMANCE_CONFIG[key] = value
    
    return {
        'directional': DIRECTIONAL_CONFIG,
        'visualization': VISUALIZATION_CONFIG,
        'statistics': STATISTICS_CONFIG,
        'performance': PERFORMANCE_CONFIG
    }

def save_config_to_file(filename='directional_config.json'):
    """
    Save current configuration to file
    
    Args:
        filename: Name of the configuration file
    """
    import json
    from datetime import datetime
    
    config_data = {
        'timestamp': datetime.now().isoformat(),
        'directional_config': DIRECTIONAL_CONFIG,
        'zone_config': ZONE_CONFIG,
        'visualization_config': VISUALIZATION_CONFIG,
        'direction_colors': DIRECTION_COLORS,
        'zone_colors': ZONE_COLORS,
        'statistics_config': STATISTICS_CONFIG,
        'performance_config': PERFORMANCE_CONFIG,
        'movement_analysis_config': MOVEMENT_ANALYSIS_CONFIG,
        'alert_config': ALERT_CONFIG,
        'counting_lines_config': COUNTING_LINES_CONFIG,
        'export_config': EXPORT_CONFIG,
        'ui_config': UI_CONFIG,
        'keyboard_shortcuts': KEYBOARD_SHORTCUTS
    }
    
    with open(filename, 'w') as f:
        json.dump(config_data, f, indent=2)
    
    print(f"Configuration saved to {filename}")

def load_config_from_file(filename='directional_config.json'):
    """
    Load configuration from file
    
    Args:
        filename: Name of the configuration file
    
    Returns:
        Loaded configuration dictionary
    """
    import json
    
    try:
        with open(filename, 'r') as f:
            config_data = json.load(f)
        
        # Update global configuration variables
        globals().update({
            'DIRECTIONAL_CONFIG': config_data.get('directional_config', DIRECTIONAL_CONFIG),
            'ZONE_CONFIG': config_data.get('zone_config', ZONE_CONFIG),
            'VISUALIZATION_CONFIG': config_data.get('visualization_config', VISUALIZATION_CONFIG),
            'DIRECTION_COLORS': config_data.get('direction_colors', DIRECTION_COLORS),
            'ZONE_COLORS': config_data.get('zone_colors', ZONE_COLORS),
            'STATISTICS_CONFIG': config_data.get('statistics_config', STATISTICS_CONFIG),
            'PERFORMANCE_CONFIG': config_data.get('performance_config', PERFORMANCE_CONFIG),
            'MOVEMENT_ANALYSIS_CONFIG': config_data.get('movement_analysis_config', MOVEMENT_ANALYSIS_CONFIG),
            'ALERT_CONFIG': config_data.get('alert_config', ALERT_CONFIG),
            'COUNTING_LINES_CONFIG': config_data.get('counting_lines_config', COUNTING_LINES_CONFIG),
            'EXPORT_CONFIG': config_data.get('export_config', EXPORT_CONFIG),
            'UI_CONFIG': config_data.get('ui_config', UI_CONFIG),
            'KEYBOARD_SHORTCUTS': config_data.get('keyboard_shortcuts', KEYBOARD_SHORTCUTS)
        })
        
        print(f"Configuration loaded from {filename}")
        return config_data
        
    except FileNotFoundError:
        print(f"Configuration file {filename} not found. Using default settings.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing configuration file: {e}")
        return None

# Configuration validation on import
if __name__ == "__main__":
    # Validate configuration when run directly
    errors = validate_config()
    if errors:
        print("Configuration validation errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("Configuration validation passed!")
    
    # Example usage
    print("\nAvailable presets:")
    for preset_name in PRESETS.keys():
        print(f"  - {preset_name}")
    
    print(f"\nCurrent movement threshold: {DIRECTIONAL_CONFIG['movement_threshold']}")
    print(f"Current history length: {DIRECTIONAL_CONFIG['history_length']}")
    
    # Demonstrate preset application
    print(f"\nApplying 'detailed' preset...")
    apply_preset('detailed')
    print(f"New movement threshold: {DIRECTIONAL_CONFIG['movement_threshold']}")
    print(f"New history length: {DIRECTIONAL_CONFIG['history_length']}")
    
    # Save and load example
    save_config_to_file('example_config.json')
    load_config_from_file('example_config.json')