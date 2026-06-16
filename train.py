import torch
from torch.utils.data import DataLoader
from dataset import ContrastiveDataset
from model import SimCLR
from loss import nt_xent_loss

def train_simclr():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SimCLR on: {device}")

    dataset = ContrastiveDataset()
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, drop_last=True)

    model = SimCLR().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for epoch in range(3):
        epoch_loss = 0
        for view_i, view_j in dataloader:
            view_i, view_j = view_i.to(device), view_j.to(device)

            optimizer.zero_grad()
            z_i = model(view_i)
            z_j = model(view_j)

            loss = nt_xent_loss(z_i, z_j)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch {epoch+1} | NT-Xent Contrastive Loss: {epoch_loss/len(dataloader):.4f}")

if __name__ == "__main__":
    train_simclr()
