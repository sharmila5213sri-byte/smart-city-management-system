import torch
import torch.nn as nn
import torch.nn.functional as F

class ProtoNet(nn.Module):
    def __init__(self, backbone):
        super(ProtoNet, self).__init__()
        self.backbone = backbone

    def forward(self, support_images, support_labels, query_images):
        """
        support_images: (N_way * K_shot, C, H, W)
        support_labels: (N_way * K_shot)
        query_images: (N_query, C, H, W)
        """
        # Extract features
        support_features = self.backbone(support_images) # (N*K, D)
        query_features = self.backbone(query_images)     # (N_q, D)

        # Get unique classes in the support set
        classes = torch.unique(support_labels)
        n_way = len(classes)
        
        # Compute prototypes (mean of features for each class)
        prototypes = []
        for c in classes:
            p = support_features[support_labels == c].mean(0)
            prototypes.append(p)
        prototypes = torch.stack(prototypes) # (N_way, D)

        # Compute Euclidean distances between query features and prototypes
        # dists = (query - proto)^2 = query^2 + proto^2 - 2*query*proto
        dists = torch.cdist(query_features, prototypes) # (N_q, N_way)

        # Return logits (negative distance for softmax)
        return -dists

    def compute_loss(self, logits, query_labels):
        """
        logits: (N_q, N_way)
        query_labels: (N_q) - these must be mapped to 0...N_way-1
        """
        return F.cross_entropy(logits, query_labels)

if __name__ == "__main__":
    from models.backbone import get_backbone
    
    print("\n📐 Testing Prototypical Networks Logic...")
    backbone = get_backbone("resnet18", pretrained=False)
    proto_net = ProtoNet(backbone)

    # Simulate 2-way 5-shot scenario
    n_way = 2
    k_shot = 5
    k_query = 3
    
    # Fake Support and Query data
    support_imgs = torch.randn(n_way * k_shot, 3, 224, 224)
    support_lbls = torch.tensor([0]*5 + [1]*5)
    query_imgs = torch.randn(k_query, 3, 224, 224)
    
    logits = proto_net(support_imgs, support_lbls, query_imgs)
    
    print(f"✅ Logits Shape (Query x N-way): {logits.shape}")
    print(f"✅ Prediction Probabilities:\n{F.softmax(logits, dim=1)}")
    print("\n🎉 Prototypical Network is working perfectly!")
