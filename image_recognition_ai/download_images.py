"""
Download images from OpenImages V7 Dataset
Specifically for hotel inventory items
"""

import requests
import pandas as pd
from pathlib import Path
import time
from tqdm import tqdm

class OpenImagesDownloader:
    def __init__(self, output_dir="data/raw-images"):
        """
        Initialize OpenImages V7 downloader
        
        Args:
            output_dir: Directory to save downloaded images
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # OpenImages V7 base URLs
        self.base_url = "https://storage.googleapis.com/openimages/v7"
        
        # CSV URLs for annotations
        self.annotations_urls = {
            'train': f"{self.base_url}/oidv7-train-annotations-bbox.csv",
            'validation': f"{self.base_url}/oidv7-validation-annotations-bbox.csv",
            'test': f"{self.base_url}/oidv7-test-annotations-bbox.csv"
        }
        
        # Class descriptions URL
        self.class_descriptions_url = f"{self.base_url}/oidv7-class-descriptions-boxable.csv"
        
        # Image URLs base
        self.image_url_base = "https://storage.googleapis.com/openimages/v7"
        
    def download_annotations(self, split='train'):
        """
        Download annotation file for a split
        
        Args:
            split: 'train', 'validation', or 'test'
        """
        print(f"Downloading {split} annotations (this may take a while)...")
        
        url = self.annotations_urls.get(split)
        if not url:
            print(f"Invalid split: {split}")
            return None
        
        try:
            # Download in chunks
            df = pd.read_csv(url)
            print(f"Loaded {len(df)} annotations for {split}")
            return df
        except Exception as e:
            print(f"Error downloading annotations: {e}")
            return None
    
    def download_images_for_class(self, class_label_id, class_name, 
                                  num_images=100, split='train'):
        """
        Download images for a specific class
        
        Args:
            class_label_id: OpenImages class ID (e.g., '/m/01s55n')
            class_name: Human-readable name (e.g., 'Towel')
            num_images: Number of images to download
            split: 'train', 'validation', or 'test'
        """
        print(f"\nDownloading {num_images} images for class: {class_name}")
        
        # Download annotations
        annotations = self.download_annotations(split)
        if annotations is None:
            return 0
        
        # Filter for this class
        class_annotations = annotations[annotations['LabelName'] == class_label_id]
        print(f"Found {len(class_annotations)} annotations for {class_name}")
        
        if len(class_annotations) == 0:
            print(f"No images found for {class_name}")
            return 0
        
        # Get unique image IDs
        image_ids = class_annotations['ImageID'].unique()[:num_images]
        
        # Create output directory for this class
        class_dir = self.output_dir / class_name.lower().replace(' ', '_')
        class_dir.mkdir(exist_ok=True)
        
        # Download images
        downloaded = 0
        for image_id in tqdm(image_ids, desc=f"Downloading {class_name}"):
            try:
                # Construct image URL
                # OpenImages V7 uses format: split/ImageID.jpg
                image_url = f"{self.image_url_base}/{split}/{image_id}.jpg"
                
                # Download image
                response = requests.get(image_url, timeout=10)
                response.raise_for_status()
                
                # Save image
                image_path = class_dir / f"{image_id}.jpg"
                with open(image_path, 'wb') as f:
                    f.write(response.content)
                
                # Save corresponding annotations
                img_annotations = class_annotations[class_annotations['ImageID'] == image_id]
                self._save_annotations(img_annotations, image_id, class_dir)
                
                downloaded += 1
                time.sleep(0.1)  # Rate limiting
                
            except requests.exceptions.RequestException as e:
                print(f"Failed to download {image_id}: {e}")
                continue
            except Exception as e:
                print(f"Error processing {image_id}: {e}")
                continue
        
        print(f"Downloaded {downloaded} images for {class_name}")
        return downloaded
    
    def _save_annotations(self, annotations, image_id, output_dir):
        """
        Save bounding box annotations in YOLO format
        
        Args:
            annotations: DataFrame with annotations for this image
            image_id: Image ID
            output_dir: Directory to save annotations
        """
        try:
            annotation_file = output_dir / f"{image_id}.txt"
            
            with open(annotation_file, 'w') as f:
                for _, ann in annotations.iterrows():
                    # OpenImages format: XMin, XMax, YMin, YMax (normalized 0-1)
                    x_center = (ann['XMin'] + ann['XMax']) / 2
                    y_center = (ann['YMin'] + ann['YMax']) / 2
                    width = ann['XMax'] - ann['XMin']
                    height = ann['YMax'] - ann['YMin']
                    
                    # YOLO format: class_id x_center y_center width height
                    # Using 0 as class ID (adjust based on your classes)
                    f.write(f"0 {x_center} {y_center} {width} {height}\n")
                    
        except Exception as e:
            print(f"Error saving annotations: {e}")

# Usage
if __name__ == "__main__":
    # Initialize downloader
    downloader = OpenImagesDownloader(output_dir="data/openimages-hotel")
    
    # Hotel-related classes available in OpenImages V7
    hotel_classes = {
        '/m/01s55n': 'Towel',
    }
    
    print("="*60)
    print("HOTEL INVENTORY IMAGE DOWNLOADER")
    print("="*60)
    print("\nAvailable classes:")
    for class_id, class_name in hotel_classes.items():
        print(f"  {class_id}: {class_name}")
    
    print("\n" + "="*60)
    
    # Download images for each class
    for class_id, class_name in hotel_classes.items():
        downloader.download_images_for_class(
            class_label_id=class_id,
            class_name=class_name,
            num_images=100,  # Adjust this number as needed
            split='train'
        )
        print()  # Empty line between classes
    
    print("="*60)
    print("DOWNLOAD COMPLETE!")
    print(f"Images saved to: {downloader.output_dir}")
    print("="*60)
