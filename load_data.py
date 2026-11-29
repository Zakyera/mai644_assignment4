
import torch
from torchvision import datasets, transforms

transform = transforms.Compose([transforms.ToTensor()])
trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)

# c1=0 corresponds to airplanes
# c2=1 corresponds to automobiles
def load_data(c1=0, c2=1, am=300):

  # Extract data and labels as tensors
  x_train = torch.stack([img for img, _ in trainset])
  y_train = torch.tensor([label for _, label in trainset])

  # Get indices for class c1
  inds1 = (y_train == c1).nonzero(as_tuple=True)[0][:am]
  x1 = x_train[inds1]
  y1 = torch.ones_like(y_train[inds1])

  # Get indices for class c2
  inds2 = (y_train == c2).nonzero(as_tuple=True)[0][:am]
  x2 = x_train[inds2]
  y2 = torch.zeros_like(y_train[inds2])

  test_tot = 100
  train_tot = am - test_tot

  return (
    x1[:train_tot], x2[:train_tot], y1[:train_tot], y2[:train_tot],
    x1[train_tot:], x2[train_tot:], y1[train_tot:], y2[train_tot:]
  )