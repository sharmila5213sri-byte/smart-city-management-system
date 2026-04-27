import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random
from PIL import Image
import os

class ChestXrayDataset(Dataset):
    """
    Mock dataset for development. In a real scenario, this would load images from disk.
    """
    def __init__(self, data_dir=None, transform=None, num_samples=100):
        self.transform = transform
        self.classes = ['NORMAL', 'PNEUMONIA']
        
        # Simulating data if directory doesn't exist
        self.data = []
        if data_dir and os.path.exists(data_dir):
            for idx, cls in enumerate(self.classes):
                cls_path = os.path.join(data_dir, cls)
                if os.path.exists(cls_path):
                    for img_name in os.listdir(cls_path):
                        if img_name.endswith(('.jpeg', '.jpg', '.png')):
                            self.data.append((os.path.join(cls_path, img_name), idx))
        else:
            # Generate dummy data for testing the pipeline
            for i in range(num_samples):
                dummy_img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                label = random.randint(0, 1)
                self.data.append((dummy_img, label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_info, label = self.data[idx]
        if isinstance(img_info, str):
            img = Image.open(img_info).convert('RGB')
        else:
            img = img_info
            
        if self.transform:
            img = self.transform(img)
        return img, label

class EpisodicSampler:
    def __init__(self, labels, n_way, k_shot, k_query, n_episodes):
        self.labels = np.array(labels)
        self.n_way = n_way
        self.k_shot = k_shot
        self.k_query = k_query
        self.n_episodes = n_episodes
        self.classes = np.unique(self.labels)

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for _ in range(self.n_episodes):
            episode_indices = []
            # Sample N classes
            sampled_classes = np.random.choice(self.classes, self.n_way, replace=False)
            
            support_indices = []
            query_indices = []
            
            for cls in sampled_classes:
                cls_indices = np.where(self.labels == cls)[0]
                # Sample K+Q images for this class
                selected_indices = np.random.choice(cls_indices, self.k_shot + self.k_query, replace=False)
                
                support_indices.extend(selected_indices[:self.k_shot])
                query_indices.extend(selected_indices[self.k_shot:])
            
            yield support_indices + query_indices

def get_episodic_loader(dataset, n_way, k_shot, k_query, n_episodes):
    labels = [label for _, label in dataset.data]
    sampler = EpisodicSampler(labels, n_way, k_shot, k_query, n_episodes)
    
    # Custom collate function not strictly needed if we use the indices directly
    # but we need to ensure the batch is returned in a usable way
    def collate_fn(batch):
        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch])
        return images, labels

    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn)

if __name__ == "__main__":
    from torchvision import transforms
    
    print("\n📦 Testing Episodic Data Loader...")
    
    # 1. Initialize dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    dataset = ChestXrayDataset(transform=transform, num_samples=50)
    print(f"✅ Dataset initialized with {len(dataset)} samples.")

    # 2. Setup Episodic Loader (2-way, 5-shot, 2-query)
    n_way = 2
    k_shot = 5
    k_query = 2
    n_episodes = 1
    
    loader = get_episodic_loader(dataset, n_way, k_shot, k_query, n_episodes)
    
    # 3. Sample one episode
    for images, labels in loader:
        print(f"\n--- Episode Sampled ---")
        print(f"Total Batch Shape: {images.shape}") # Should be (14, 3, 224, 224) since (5+2)*2 = 14
        
        n_support = n_way * k_shot
        support_images = images[:n_support]
        query_images = images[n_support:]
        
        print(f"Support Set: {support_images.shape} (N-way * K-shot)")
        print(f"Query Set:   {query_images.shape}   (N-way * K-query)")
        print(f"Labels:      {labels.tolist()}")
    
    print("\n🎉 Episodic Loader is working perfectly!")
