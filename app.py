from flask import Flask, render_template, request
import torch
import torch.nn as nn
from transformers import DebertaTokenizer, DebertaModel

app = Flask(__name__)

# =========================
# LOAD TOKENIZER
# =========================
tokenizer = DebertaTokenizer.from_pretrained("microsoft/deberta-base")

# =========================
# MODEL ARCHITECTURE
# =========================

class CapsuleLayer(nn.Module):
    def __init__(self, input_dim, num_capsules, capsule_dim):
        super(CapsuleLayer, self).__init__()
        self.fc = nn.Linear(input_dim, num_capsules * capsule_dim)
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim

    def forward(self, x):
        x = self.fc(x)
        x = x.view(x.size(0), self.num_capsules, self.capsule_dim)
        x = torch.norm(x, dim=-1)
        return x


class HybridModel(nn.Module):
    def __init__(self):
        super(HybridModel, self).__init__()
        self.deberta = DebertaModel.from_pretrained("microsoft/deberta-base")
        hidden_size = self.deberta.config.hidden_size

        self.dropout = nn.Dropout(0.3)
        self.capsule = CapsuleLayer(hidden_size, 10, 16)
        self.classifier = nn.Linear(10, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        cls_embedding = self.dropout(cls_embedding)

        caps_output = self.capsule(cls_embedding)
        logits = self.classifier(caps_output)
        return logits


# =========================
# LOAD TRAINED MODEL
# =========================

device = torch.device("cpu")
model = HybridModel().to(device)
model.load_state_dict(torch.load("best_model.pt", map_location=device))
model.eval()


# =========================
# ROUTES
# =========================

@app.route("/")
def home():
    # Send empty article initially
    return render_template("index.html", article="")


@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["news"]

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        outputs = model(
            inputs["input_ids"],
            inputs["attention_mask"]
        )
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, dim=1)

    label = "Real News 🟢" if predicted.item() == 1 else "Fake News 🔴"
    confidence_score = round(confidence.item() * 100, 2)

    return render_template(
        "index.html",
        prediction=label,
        confidence=confidence_score,
        article=text
    )


if __name__ == "__main__":
    app.run(debug=True)