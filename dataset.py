class ContrastiveDataset(Dataset):
    def __init__(self, num_samples=1000):
        self.data = torch.rand(num_samples, 3, 64, 64)
        self.transform = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]
        view_i = self.transform(img)
        view_j = self.transform(img)
        return view_i, view_j
