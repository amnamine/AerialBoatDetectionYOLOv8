from ultralytics import YOLO

# Load the model
model = YOLO('ships.pt')

# Get number of classes
num_classes = len(model.names)

# Print model information
print(f"Number of classes: {num_classes}")
print("\nClass names:")
for class_id, class_name in model.names.items():
    print(f"Class {class_id}: {class_name}")
