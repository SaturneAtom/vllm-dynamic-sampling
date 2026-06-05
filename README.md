## Usage

**Build** (depuis la racine du repo, avec un dossier `models/` contenant le modèle) :
```bash
docker build -f Dockerfile.custom -t vllm-custom .
```

**Run** :
```bash
docker run --gpus all -p 8000:8000 \
  -v /path/to/your/models:/models \
  vllm-custom \
  --model /models/<model_name>
```

> Le dossier `models/` n'est pas inclus dans le repo (trop lourd). Placez-y votre modèle HuggingFace localement avant de builder, ou montez-le via `-v` au `docker run`.

---

## Initial hypothesis
My intuition: in French, the prefix "re-" encodes recursivity of action 
(refaire = redo, revoir = review, réfléchir = reflect, reconsidérer = 
reconsider, revenir = come back...). These words imply returning to 
something already done — a form of caution and deliberation.

Question: if I boost the "re" token at sampling time, does it push 
the model toward more cautious / reflective behavior? The idea being 
that by increasing the probability of tokens associated with 
recursivity, we bias generation toward thought patterns that iterate 
and loop back on themselves.

## Result
❌ Doesn't work. The model produces incoherent text or simply ignores 
the boost.

## Why it fails
- The tokenizer's "re" token ≠ the French prefix "re-". The boost fires 
  on "notre", "votre", "encore" just as much as on "refaire" or 
  "réfléchir".
- A boost on a single token doesn't induce behavior that spans multiple 
  sentences (reflection, caution). It's too local.
- Strong bias → unreadable text. Weak bias → the model compensates and 
  ignores it.
- Fundamentally: the semantic recursivity of the "re-" prefix is an 
  emergent property of the full words' meaning, not a property of the 
  prefix itself. Boosting the form doesn't reconstruct the meaning.

## Conclusion
This experiment suggests that simple surface-level token boosting is not the right abstraction layer for inducing complex behaviors such as caution or reflection. You'd need to intervene on activations / residual stream, or use a system prompt — which costs nothing and works better.
