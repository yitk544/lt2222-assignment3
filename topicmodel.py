import torch.nn as nn

class TopicModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(TopicModel, self).__init__()
        self.layer0 = nn.Linear(input_dim, 64)
        self.relu = nn.ReLU()
        self.layer1 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.layer0(x)
        x = self.relu(x)
        x = self.layer1(x)
        return x