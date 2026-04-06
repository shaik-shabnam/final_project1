"""
Simple script to create necessary directories
"""
import os

directories = [
    'backend/data',
    'backend/models',
    'frontend'
]

for directory in directories:
    os.makedirs(directory, exist_ok=True)
    print(f"✓ Created directory: {directory}")

print("\nAll directories created successfully!")
