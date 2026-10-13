import torch
import torch.nn as nn
from transformers import AutoModel

class XLMRobertaBaseline(nn.Module):
    """
    Text-only baseline using XLM-RoBERTa
    """
    def __init__(self, model_name="xml-roberta-base", num_aspects=4, num_classes=4):
        super(XLMRobertaBaseline, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_dim = self.transformer.config.hidden_size
        
        # Parallel classification heads for each aspect
        self.aspect_heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, num_classes)
            ) for _ in range(num_aspects)
        ])
        
    def forward(self, input_ids, attention_mask, emoji_features=None):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation (first token)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        logits = [head(cls_output) for head in self.aspect_heads]
        return logits


class XLMRobertaConcat(nn.Module):
    """
    Baseline model that simple concatenates CLS token and emoji features
    """
    def __init__(self, model_name="xml-roberta-base", num_aspects=4, num_classes=4, emoji_dim=4):
        super(XLMRobertaConcat, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_dim = self.transformer.config.hidden_size
        
        # Parallel classification heads for each aspect
        # Input size is hidden_dim + emoji_dim
        self.aspect_heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(hidden_dim + emoji_dim, num_classes)
            ) for _ in range(num_aspects)
        ])
        
    def forward(self, input_ids, attention_mask, emoji_features):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        
        # Concatenate text features and emoji features
        fused_output = torch.cat((cls_output, emoji_features), dim=-1)
        
        logits = [head(fused_output) for head in self.aspect_heads]
        return logits


class XLMRobertaGatedFusion(nn.Module):
    """
    Proposed Novel Model (XLM-R-EGF) with Gated Emoji-Text Fusion
    """
    def __init__(self, model_name="xml-roberta-base", num_aspects=4, num_classes=4, emoji_dim=4):
        super(XLMRobertaGatedFusion, self).__init__()
        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_dim = self.transformer.config.hidden_size
        
        # Project raw emoji features to hidden_dim
        self.emoji_projection = nn.Sequential(
            nn.Linear(emoji_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Gate network to decide how to fuse text and emoji
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        
        # Text and emoji transformation layers prior to fusion
        self.text_transform = nn.Linear(hidden_dim, hidden_dim)
        
        # Parallel classification heads for each aspect
        self.aspect_heads = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, num_classes)
            ) for _ in range(num_aspects)
        ])
        
    def forward(self, input_ids, attention_mask, emoji_features):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        h_text = outputs.last_hidden_state[:, 0, :] # [batch_size, hidden_dim]
        
        # 1. Project emojis
        h_emoji = self.emoji_projection(emoji_features) # [batch_size, hidden_dim]
        
        # 2. Compute Gating Vector
        # Concatenate text and projected emoji representations
        combined = torch.cat((h_text, h_emoji), dim=-1) # [batch_size, hidden_dim * 2]
        gate = self.gate_network(combined) # [batch_size, hidden_dim]
        
        # 3. Perform Gated Fusion
        # Dynamic blending of transformed text and emoji representations
        h_text_transformed = self.text_transform(h_text)
        h_fused = gate * h_text_transformed + (1 - gate) * h_emoji
        
        # 4. Predict
        logits = [head(h_fused) for head in self.aspect_heads]
        return logits
