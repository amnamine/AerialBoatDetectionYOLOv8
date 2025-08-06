import tkinter as tk
from tkinter import filedialog, messagebox, font
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import os

class ShipDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Ship Detection System")
        self.root.geometry("1000x800")
        self.root.configure(bg='#2C3E50')

        self.model = None
        self.current_image = None
        self.original_image = None
        self.photo = None

        # Create title frame
        title_frame = tk.Frame(root, bg='#2C3E50')
        title_frame.pack(pady=20)

        # Add boat icon
        icon_font = font.Font(family="Helvetica", size=32)
        boat_icon = tk.Label(title_frame, text="⛴", font=icon_font, 
                           bg='#2C3E50', fg='#ECF0F1')
        boat_icon.pack(side=tk.LEFT, padx=10)

        # Create title with modified placement
        title_font = font.Font(family="Helvetica", size=24, weight="bold")
        title = tk.Label(title_frame, text="Ship Detection with YOLOv8", 
                        font=title_font, bg='#2C3E50', fg='#ECF0F1')
        title.pack(side=tk.LEFT, padx=10)

        # Create main frame
        self.main_frame = tk.Frame(root, bg='#2C3E50')
        self.main_frame.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

        # Create image display area with border
        self.image_frame = tk.Frame(self.main_frame, bg='#34495E', 
                                  highlightbackground="#3498DB", 
                                  highlightthickness=2)
        self.image_frame.pack(pady=15)
        
        self.image_label = tk.Label(self.image_frame, bg='#34495E')
        self.image_label.pack(padx=10, pady=10)

        # Create buttons frame
        self.button_frame = tk.Frame(self.main_frame, bg='#2C3E50')
        self.button_frame.pack(pady=20)

        # Button styles
        button_font = font.Font(family="Helvetica", size=12, weight="bold")
        button_width = 18
        button_height = 2

        # Create buttons with hover effect
        self.load_model_btn = self.create_button(self.button_frame, "Load Model", 
                                               self.load_model, '#27AE60', button_font,
                                               button_width, button_height)
        self.predict_btn = self.create_button(self.button_frame, "Predict", 
                                           self.predict, '#2980B9', button_font,
                                           button_width, button_height, state=tk.DISABLED)
        self.reset_btn = self.create_button(self.button_frame, "Reset", 
                                         self.reset, '#C0392B', button_font,
                                         button_width, button_height, state=tk.DISABLED)

        # Status label with better visibility
        status_font = font.Font(family="Helvetica", size=11)
        self.status_label = tk.Label(self.main_frame, text="Status: Ready", 
                                   font=status_font, bg='#2C3E50', fg='#E74C3C')
        self.status_label.pack(pady=15)

    def create_button(self, parent, text, command, color, font, width, height, state=tk.NORMAL):
        btn = tk.Button(parent, text=text, command=command, font=font,
                       width=width, height=height, state=state,
                       bg=color, fg='white', relief='raised')
        
        # Hover effects
        btn.bind('<Enter>', lambda e, b=btn, c=color: self.on_hover(b, c))
        btn.bind('<Leave>', lambda e, b=btn, c=color: self.on_leave(b, c))
        
        btn.pack(side=tk.LEFT, padx=10)
        return btn

    def on_hover(self, button, color):
        # Darken color on hover
        button.configure(bg=self.adjust_color(color, -20))

    def on_leave(self, button, color):
        # Restore original color
        button.configure(bg=color)

    def adjust_color(self, color, amount):
        # Adjust hex color brightness
        c = tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
        c = tuple(max(0, min(255, x + amount)) for x in c)
        return f'#{c[0]:02x}{c[1]:02x}{c[2]:02x}'

    def load_model(self):
        try:
            self.model = YOLO('ships.pt')
            self.status_label.config(text="Status: Model loaded successfully", fg='#2ECC71')
            self.predict_btn.config(state=tk.NORMAL)
            
            file_path = filedialog.askopenfilename(
                filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")])
            
            if file_path:
                self.original_image = cv2.imread(file_path)  # Store original
                self.current_image = self.original_image.copy()
                self.display_image(self.current_image)
                self.reset_btn.config(state=tk.NORMAL)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")

    def predict(self):
        if self.current_image is not None and self.model is not None:
            try:
                results = self.model(self.current_image)
                annotated_image = results[0].plot()
                self.current_image = annotated_image  # Update current image
                self.display_image(annotated_image)
                self.status_label.config(text="Status: Prediction completed", fg='#2ECC71')
            except Exception as e:
                messagebox.showerror("Error", f"Prediction failed: {str(e)}")

    def reset(self):
        # Clear everything
        self.current_image = None
        self.original_image = None
        self.photo = None
        self.image_label.config(image='')
        self.predict_btn.config(state=tk.DISABLED)
        self.reset_btn.config(state=tk.DISABLED)
        self.status_label.config(text="Status: Image cleared", fg='#F1C40F')

    def display_image(self, image):
        # Resize image to fit the window while maintaining aspect ratio
        height, width = image.shape[:2]
        max_height = 400
        max_width = 700
        
        # Calculate scaling factor
        scale = min(max_width/width, max_height/height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_width, new_height))
        
        # Convert to PhotoImage
        image_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        self.photo = ImageTk.PhotoImage(image=image_pil)
        
        # Update label
        self.image_label.config(image=self.photo)
        self.image_label.image = self.photo

if __name__ == "__main__":
    root = tk.Tk()
    app = ShipDetectionGUI(root)
    root.mainloop()
