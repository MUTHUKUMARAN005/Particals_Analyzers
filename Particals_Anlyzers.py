import cv2
import numpy as np
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

class ParticleAnalyzer:
    def __init__(self, min_area=30, max_area=3000):
        self.min_area = min_area
        self.max_area = max_area
        # Define color mapping for visualization
        self.color_map = {
            'Red': (0, 0, 255),
            'Green': (0, 255, 0),
            'Blue': (255, 0, 0),
            'Yellow': (0, 255, 255),
            'White': (255, 255, 255),
            'Black': (0, 0, 0),
            'Gray': (128, 128, 128),
            'Mixed': (128, 128, 128)
        }
        
    def detect_color(self, frame, contour):
        """Detect dominant color of particle"""
        # Create mask for the contour
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Get mean color in the masked region
        mean_color = cv2.mean(frame, mask=mask)[:3]
        b, g, r = mean_color
        
        # Determine dominant color
        if r > g and r > b:
            if r > 150 and (g < 100 and b < 100):
                return "Red"
            elif r > 100 and g > 100 and b < 100:
                return "Yellow"
        elif g > r and g > b:
            if g > 150 and (r < 100 and b < 100):
                return "Green"
        elif b > r and b > g:
            if b > 150 and (r < 100 and g < 100):
                return "Blue"
        
        # Check for white/gray particles
        if r > 200 and g > 200 and b > 200:
            return "White"
        elif abs(r - g) < 30 and abs(g - b) < 30 and abs(r - b) < 30:
            if r < 100:
                return "Black"
            else:
                return "Gray"
        
        # Default case
        return "Mixed"
    
    def analyze_frame(self, frame):
        """Analyze frame and count particles with color detection"""
        # Convert to grayscale for particle detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply adaptive threshold for better results under varying lighting
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Remove noise
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and analyze
        valid_particles = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if self.min_area < area < self.max_area:
                # Calculate properties
                x, y, w, h = cv2.boundingRect(cnt)
                perimeter = cv2.arcLength(cnt, True)
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                
                # Detect color
                color_name = self.detect_color(frame, cnt)
                color_bgr = self.color_map.get(color_name, (128, 128, 128))
                
                valid_particles.append({
                    'contour': cnt,
                    'area': area,
                    'center': (x + w//2, y + h//2),
                    'bounding_rect': (x, y, w, h),
                    'circularity': circularity,
                    'color_name': color_name,
                    'color_bgr': color_bgr
                })
        
        return valid_particles, binary

    def draw_analysis(self, frame, particles):
        """Draw particle analysis with color information"""
        for i, particle in enumerate(particles):
            cnt = particle['contour']
            center = particle['center']
            x, y, w, h = particle['bounding_rect']
            color_name = particle['color_name']
            color_bgr = particle['color_bgr']
            
            # Draw contour with detected color
            cv2.drawContours(frame, [cnt], -1, [int(x) for x in color_bgr], 2)
            
            # Draw bounding rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), color_bgr, 1)
            
            # Draw center point
            cv2.circle(frame, center, 3, color_bgr, -1)
            
            # Add labels
            label = f'{i+1}: {color_name}'
            cv2.putText(frame, label, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_bgr, 1)
        
        return frame

    def create_pie_chart(self, particles):
        """Create pie chart visualization of color distribution"""
        if not particles:
            # Return empty chart if no particles
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.text(0.5, 0.5, 'No Particles Detected', 
                   horizontalalignment='center', verticalalignment='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_title('Color Distribution')
        else:
            # Count particles by color
            color_counts = {}
            for p in particles:
                color = p['color_name']
                color_counts[color] = color_counts.get(color, 0) + 1
            
            # Prepare data for pie chart
            labels = list(color_counts.keys())
            sizes = list(color_counts.values())
            
            # Define colors for pie chart (BGR to RGB conversion)
            colors = []
            for label in labels:
                bgr = self.color_map[label]
                rgb = (bgr[2]/255, bgr[1]/255, bgr[0]/255)  # Convert BGR to RGB
                colors.append(rgb)
            
            # Create pie chart
            fig, ax = plt.subplots(figsize=(5, 5))
            wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                             colors=colors, startangle=90)
            ax.set_title('Particle Color Distribution')
            
            # Improve text visibility
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
        
        # Convert matplotlib figure to OpenCV image
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = canvas.buffer_rgba()
        chart_array = np.asarray(buf)
        chart_bgr = cv2.cvtColor(chart_array, cv2.COLOR_RGBA2BGR)
        
        plt.close(fig)  # Close figure to free memory
        return chart_bgr

def main():
    # Initialize analyzer
    analyzer = ParticleAnalyzer(min_area=30, max_area=3000)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Particle Analyzer with Pie Chart Visualization")
    print("Press 'q' to quit, 's' to save image")
    
    frame_count = 0
    fps = 0
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Analyze particles
        particles, binary_mask = analyzer.analyze_frame(frame)
        particle_count = len(particles)
        
        # Draw analysis
        annotated_frame = analyzer.draw_analysis(frame.copy(), particles)
        
        # Create pie chart
        pie_chart = analyzer.create_pie_chart(particles)
        
        # Calculate FPS
        frame_count += 1
        if frame_count % 10 == 0:
            end_time = time.time()
            fps = 10 / (end_time - start_time)
            start_time = end_time
        
        # Display information
        cv2.putText(annotated_frame, f'Particles: {particle_count}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f'FPS: {fps:.1f}', 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Create statistics panel
        stats_frame = np.zeros((150, 400, 3), dtype=np.uint8)
        cv2.putText(stats_frame, f'Total Particles: {particle_count}', 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if particles:
            # Calculate statistics
            areas = [p['area'] for p in particles]
            avg_area = np.mean(areas)
            cv2.putText(stats_frame, f'Avg Area: {avg_area:.1f}', 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            circularities = [p['circularity'] for p in particles]
            avg_circularity = np.mean(circularities)
            cv2.putText(stats_frame, f'Avg Circularity: {avg_circularity:.2f}', 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Resize pie chart to fit nicely
        pie_chart_resized = cv2.resize(pie_chart, (400, 400))
        
        # Show frames
        cv2.imshow('Particle Analysis', annotated_frame)
        cv2.imshow('Binary Mask', binary_mask)
        cv2.imshow('Statistics', stats_frame)
        cv2.imshow('Color Distribution Pie Chart', pie_chart_resized)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = int(time.time())
            cv2.imwrite(f'particle_analysis_{timestamp}.jpg', annotated_frame)
            cv2.imwrite(f'pie_chart_{timestamp}.jpg', pie_chart_resized)
            print(f"Saved analysis image with {particle_count} particles")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"Final particle count: {particle_count}")

if __name__ == "__main__":
    main()