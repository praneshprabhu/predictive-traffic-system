import cv2
from ultralytics import YOLO
import pandas as pd
import time
from datetime import datetime
import os
import numpy as np

class TrafficDataCollector:
    def __init__(self):
        print("=" * 50)
        print("TRAFFIC DATA COLLECTOR")
        print("=" * 50)
        
        print("\n[1/3] Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')
        print("✓ Model loaded!")
        
        print("[2/3] Opening camera...")
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(1)
        
        if not self.cap.isOpened():
            print("✗ ERROR: No camera found!")
            exit()
        
        print("✓ Camera opened!")
        
        self.vehicle_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
        self.data_file = 'traffic_data.csv'
        
        # Create CSV with headers if doesn't exist
        if not os.path.exists(self.data_file):
            df = pd.DataFrame(columns=['timestamp', 'car', 'motorcycle', 'bus', 'truck', 'total'])
            df.to_csv(self.data_file, index=False)
            print("✓ Created traffic_data.csv")
        
        self.minute_data = []
        self.last_minute = time.time()
        self.frame_count = 0
        self.tracked_vehicles = {}  # Track vehicles to avoid double counting
        self.line_y = None
        
        print("\n[3/3] Ready to collect data!")
        print("\n" + "=" * 50)
        print("INSTRUCTIONS:")
        print("  • Position camera to see moving vehicles")
        print("  • Data is saved EVERY MINUTE")
        print("  • Press 'q' to stop collection")
        print("=" * 50 + "\n")
    
    def get_frame_center(self):
        """Get center point for counting line"""
        ret, frame = self.cap.read()
        if ret:
            self.line_y = int(frame.shape[0] * 0.7)
        else:
            self.line_y = 400
        return self.line_y
    
    def collect_data(self):
        """Main data collection loop - continuous detection"""
        
        # Get counting line position
        self.get_frame_center()
        
        print("📊 Collecting data... (Press 'q' to stop)\n")
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("✗ Failed to read from camera")
                break
            
            self.frame_count += 1
            frame = cv2.flip(frame, 1)
            
            # Run detection on EVERY frame (no skipping)
            results = self.model(frame, verbose=False)
            
            # Count vehicles in this frame
            frame_vehicles = []
            frame_counts = {'car': 0, 'motorcycle': 0, 'bus': 0, 'truck': 0, 'total': 0}
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        cls = int(box.cls[0])
                        if cls in self.vehicle_classes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            center_x = (x1 + x2) // 2
                            center_y = (y1 + y2) // 2
                            vehicle_type = self.vehicle_classes[cls]
                            
                            frame_counts[vehicle_type] += 1
                            frame_counts['total'] += 1
                            
                            # Track vehicle ID
                            vehicle_id = f"{vehicle_type}_{center_x}_{center_y}_{self.frame_count}"
                            frame_vehicles.append(vehicle_id)
                            
                            # Draw on frame
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                            cv2.putText(frame, vehicle_type, (x1, y1-10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                            cv2.circle(frame, (center_x, center_y), 4, (0, 0, 255), -1)
            
            # Add frame data to minute collection
            self.minute_data.append(frame_counts)
            
            # Draw counting line
            if self.line_y:
                cv2.line(frame, (0, self.line_y), (frame.shape[1], self.line_y), (0, 255, 0), 3)
                cv2.putText(frame, "COUNTING AREA", (frame.shape[1]//2 - 80, self.line_y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            # Calculate time remaining in current minute
            elapsed = time.time() - self.last_minute
            remaining = max(0, 60 - int(elapsed))
            
            # Display stats on frame
            cv2.putText(frame, f"FRAME: {self.frame_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"VEHICLES NOW: {frame_counts['total']}", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"NEXT SAVE IN: {remaining}s", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            # Show total records collected
            total_records = 0
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r') as f:
                    total_records = sum(1 for _ in f) - 1
            cv2.putText(frame, f"RECORDS SAVED: {total_records}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.putText(frame, "PRESS 'q' TO STOP", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            cv2.imshow('Traffic Monitor - Press q to stop', frame)
            
            # Save data every 60 seconds
            if elapsed >= 60:
                if self.minute_data:
                    # Calculate average for the last minute
                    avg_counts = {
                        'car': np.mean([d['car'] for d in self.minute_data]),
                        'motorcycle': np.mean([d['motorcycle'] for d in self.minute_data]),
                        'bus': np.mean([d['bus'] for d in self.minute_data]),
                        'truck': np.mean([d['truck'] for d in self.minute_data]),
                        'total': np.mean([d['total'] for d in self.minute_data])
                    }
                    
                    # Round to 2 decimal places
                    avg_counts = {k: round(v, 2) for k, v in avg_counts.items()}
                    
                    # Save to CSV
                    new_row = pd.DataFrame([{
                        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'car': avg_counts['car'],
                        'motorcycle': avg_counts['motorcycle'],
                        'bus': avg_counts['bus'],
                        'truck': avg_counts['truck'],
                        'total': avg_counts['total']
                    }])
                    
                    new_row.to_csv(self.data_file, mode='a', header=False, index=False)
                    
                    # Print progress
                    total_saved = sum(1 for _ in open(self.data_file)) - 1
                    print(f"💾 [{datetime.now().strftime('%H:%M:%S')}] "
                          f"Saved - Total: {avg_counts['total']:.1f} veh/min | "
                          f"Cars: {avg_counts['car']:.1f} | "
                          f"Records: {total_saved}")
                    
                    self.minute_data = []
                
                self.last_minute = time.time()
            
            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        
        # Save any remaining data
        if self.minute_data:
            avg_counts = {
                'car': np.mean([d['car'] for d in self.minute_data]),
                'motorcycle': np.mean([d['motorcycle'] for d in self.minute_data]),
                'bus': np.mean([d['bus'] for d in self.minute_data]),
                'truck': np.mean([d['truck'] for d in self.minute_data]),
                'total': np.mean([d['total'] for d in self.minute_data])
            }
            avg_counts = {k: round(v, 2) for k, v in avg_counts.items()}
            
            new_row = pd.DataFrame([{
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'car': avg_counts['car'],
                'motorcycle': avg_counts['motorcycle'],
                'bus': avg_counts['bus'],
                'truck': avg_counts['truck'],
                'total': avg_counts['total']
            }])
            new_row.to_csv(self.data_file, mode='a', header=False, index=False)
        
        # Final summary
        print("\n" + "=" * 50)
        print("DATA COLLECTION COMPLETE")
        print("=" * 50)
        total_records = sum(1 for _ in open(self.data_file)) - 1
        print(f"✓ Total records collected: {total_records}")
        print(f"✓ File saved: {self.data_file}")
        
        # Show sample of collected data
        df = pd.read_csv(self.data_file)
        print("\n📊 Sample of collected data:")
        print(df.tail())
        print("=" * 50)

if __name__ == "__main__":
    collector = TrafficDataCollector()
    collector.collect_data()