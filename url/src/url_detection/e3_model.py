"""Small masked character CNN; no engineered URL features or pretrained model."""
import numpy as np
import torch
from torch import nn


class CharacterCNN(nn.Module):
    def __init__(self,vocabulary_size,embedding_dim=16,channels=(32,48),hidden_dim=32,dropout=.2):
        super().__init__()
        self.embedding=nn.Embedding(vocabulary_size,embedding_dim,padding_idx=0)
        # UNK never appears in a full observed-TRAIN vocabulary. Keep its unseen
        # embedding neutral instead of assigning validation-only symbols noise.
        with torch.no_grad():self.embedding.weight[1].zero_()
        self.conv1=nn.Conv1d(embedding_dim,channels[0],5,stride=2,padding=2)
        self.conv2=nn.Conv1d(channels[0],channels[1],3,stride=2,padding=1)
        self.hidden=nn.Linear(2*channels[1],hidden_dim)
        self.output=nn.Linear(hidden_dim,1)
        self.dropout=nn.Dropout(dropout)

    def forward(self,tokens):
        lengths=tokens.ne(0).sum(dim=1)
        values=self.embedding(tokens).transpose(1,2)
        values=torch.relu(self.conv1(values));lengths=(lengths+1)//2
        mask=torch.arange(values.shape[2],device=values.device)[None,:]<lengths[:,None]
        values=values*mask[:,None,:]
        values=torch.relu(self.conv2(values));lengths=(lengths+1)//2
        mask=torch.arange(values.shape[2],device=values.device)[None,:]<lengths[:,None]
        maximum=values.masked_fill(~mask[:,None,:],torch.finfo(values.dtype).min).amax(dim=2)
        mean=(values*mask[:,None,:]).sum(dim=2)/lengths.clamp_min(1)[:,None]
        maximum=torch.where(lengths[:,None]>0,maximum,torch.zeros_like(maximum))
        features=torch.cat([maximum,mean],dim=1)
        return self.output(self.dropout(torch.relu(self.hidden(features)))).squeeze(1)


def predict_scores(model,tokens,batch_size=128):
    model.eval();chunks=[]
    with torch.inference_mode():
        for start in range(0,len(tokens),batch_size):
            batch=torch.from_numpy(np.array(tokens[start:start+batch_size],dtype=np.int64))
            chunks.append(torch.sigmoid(model(batch)).numpy().astype(np.float64))
    return np.concatenate(chunks)


def load_checkpoint(path):
    checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=CharacterCNN(**checkpoint['architecture'])
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    return model,checkpoint
