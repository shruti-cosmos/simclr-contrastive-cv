import torch
import torch.nn.functional as F

def nt_xent_loss(z_i, z_j, temperature=0.5):
    # Using len() safely extracts the first dimension (16) as a true integer literal
    batch_size = len(z_i)
    representations = torch.cat([z_i, z_j], dim=0)

    similarity_matrix = F.cosine_similarity(representations.unsqueeze(1), representations.unsqueeze(0), dim=2)

    sim_ij = torch.diag(similarity_matrix, batch_size)
    sim_ji = torch.diag(similarity_matrix, -batch_size)
    positives = torch.cat([sim_ij, sim_ji], dim=0)

    mask = ~torch.eye(batch_size * 2, dtype=torch.bool, device=z_i.device)

    logits = similarity_matrix[mask].view(batch_size * 2, -1)
    labels = torch.zeros(batch_size * 2, dtype=torch.long, device=z_i.device)

    logits = torch.cat([positives.unsqueeze(1), logits], dim=1) / temperature
    return F.cross_entropy(logits, labels)
