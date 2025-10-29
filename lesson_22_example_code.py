# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 16:33:13 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np
from sklearn.decomposition import PCA

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

print("=" * 60)
print("WORD EMBEDDINGS: Teaching AI What Words Mean")
print("=" * 60)

# ============================================================================
# PART 1: Prepare the Data
# ============================================================================

# Sample corpus - simple sentences about animals and royalty
corpus = [
    # Basic animal sentences
    "the cat sits on the mat",
    "the dog sits on the mat",
    "the cat and the dog play together",
    "the cat sleeps on the sofa",
    "the dog sleeps near the door",
    "a cat is a small animal",
    "a dog is a loyal animal",
    "the cat chases the mouse",
    "the dog chases the ball",
    "the mouse runs under the table",
    "the cat drinks milk from the bowl",
    "the dog eats food from the bowl",
    "the small cat hides behind the chair",
    "the loyal dog guards the house",
    "the happy dog wags its tail",
    "the angry cat scratches the sofa",
    "the playful kitten jumps on the bed",
    "the puppy plays with the ball",
    "the cat and the kitten sleep together",
    "the dog and the puppy bark loudly",

    # Human and family relations
    "the man and the woman walk together",
    "the boy runs in the park",
    "the girl reads a book",
    "a boy is a young man",
    "a girl is a young woman",
    "the father and the mother love their children",
    "the brother plays with his sister",
    "the man works at the office",
    "the woman works at the market",
    "the children play in the garden",
    "the happy family eats dinner together",
    "the young boy helps his mother",
    "the little girl hugs her father",

    # Royal family and hierarchy
    "the king sits on the throne",
    "the queen sits on the throne",
    "the prince and the princess play together",
    "a king is a male ruler",
    "a queen is a female ruler",
    "the prince is the son of the king",
    "the princess is the daughter of the queen",
    "the king and the queen live in the palace",
    "the royal family walks in the garden",
    "the loyal knight protects the king",
    "the guard stands near the gate",
    "the servant brings food to the queen",
    "the castle has a large tower",
    "the throne is made of gold",

    # Emotions and qualities
    "the happy cat plays with the happy dog",
    "the loyal dog protects the small cat",
    "the kind woman helps the poor man",
    "the brave knight fights the dragon",
    "the angry king shouts at the guard",
    "the sad queen sits alone in the room",
    "the young prince learns from the wise teacher",
    "the wise teacher reads many books",
    "the old man tells stories to the children",
    "the cheerful girl sings a song",
    "the tired dog sleeps under the tree",

    # Actions and nature
    "the sun shines over the castle",
    "the rain falls on the garden",
    "the wind moves the trees",
    "the cat hides when it rains",
    "the dog runs after the stick",
    "the man rides a horse in the field",
    "the woman picks flowers from the garden",
    "the bird flies above the palace",
    "the fish swims in the pond",
    "the farmer feeds the animals every day",
    "the children watch the animals play"
]


print("\n📚 Sample Corpus:")
for i, sent in enumerate(corpus[:3]):
    print(f"  {i+1}. {sent}")
print(f"  ... ({len(corpus)} sentences total)")

# Tokenize and build vocabulary
def build_vocab(corpus, min_count=1):
    """Create word-to-index and index-to-word mappings"""
    words = []
    for sentence in corpus:
        words.extend(sentence.split())
    
    # Count word frequencies
    word_counts = Counter(words)
    
    # Filter by minimum count
    vocab = [word for word, count in word_counts.items() if count >= min_count]
    vocab = sorted(vocab)  # Sort for consistency
    
    # Create mappings
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    idx_to_word = {idx: word for word, idx in word_to_idx.items()}
    
    return word_to_idx, idx_to_word, word_counts

word_to_idx, idx_to_word, word_counts = build_vocab(corpus, min_count=2)
vocab_size = len(word_to_idx)

print(f"\n📖 Vocabulary Info:")
print(f"  Total unique words: {vocab_size}")
print(f"  Sample words: {list(word_to_idx.keys())[:10]}")
print(f"\n  Most common words:")
for word, count in word_counts.most_common(5):
    print(f"    '{word}': {count} times")

# ============================================================================
# PART 2: Generate Training Data (Skip-gram)
# ============================================================================

def generate_training_data(corpus, word_to_idx, window_size=2):
    """
    Generate (center_word, context_word) pairs for Skip-gram
    
    For "the cat sits on the mat" with window=2:
      - "sits" predicts: ["the", "cat", "on", "the"]
      - "cat" predicts: ["the", "sits"]
    """
    training_pairs = []
    
    for sentence in corpus:
        words = sentence.split()
        word_indices = [word_to_idx[w] for w in words if w in word_to_idx]
        
        # For each word position
        for center_pos, center_idx in enumerate(word_indices):
            # Look at surrounding words within window
            start = max(0, center_pos - window_size)
            end = min(len(word_indices), center_pos + window_size + 1)
            
            for context_pos in range(start, end):
                if context_pos != center_pos:  # Don't predict itself
                    context_idx = word_indices[context_pos]
                    training_pairs.append((center_idx, context_idx))
    
    return training_pairs

window_size = 2
training_pairs = generate_training_data(corpus, word_to_idx, window_size)

print(f"\n🎯 Training Data Generation:")
print(f"  Window size: {window_size}")
print(f"  Total training pairs: {len(training_pairs)}")
print(f"\n  Example pairs (center → context):")
for i in range(5):
    center, context = training_pairs[i]
    print(f"    '{idx_to_word[center]}' → '{idx_to_word[context]}'")

# ============================================================================
# PART 3: Build the Embedding Model
# ============================================================================

class SkipGramModel(nn.Module):
    """Simple Skip-gram model for learning word embeddings"""
    
    def __init__(self, vocab_size, embedding_dim):
        super(SkipGramModel, self).__init__()
        # Center word embeddings (what we actually care about)
        self.center_embeddings = nn.Embedding(vocab_size, embedding_dim)
        # Context word embeddings (helper for training)
        self.context_embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # Initialize with small random values
        self.center_embeddings.weight.data.uniform_(-0.1, 0.1)
        self.context_embeddings.weight.data.uniform_(-0.1, 0.1)
    
    def forward(self, center_words, context_words):
        """
        Predict how likely context_words appear near center_words
        Returns: similarity scores (higher = more likely)
        """
        # Get embeddings
        center_embeds = self.center_embeddings(center_words)  # (batch, embed_dim)
        context_embeds = self.context_embeddings(context_words)  # (batch, embed_dim)
        
        # Calculate similarity (dot product)
        scores = torch.sum(center_embeds * context_embeds, dim=1)
        return scores
    
    def get_embeddings(self):
        """Return the learned word embeddings"""
        return self.center_embeddings.weight.data

# Hyperparameters
embedding_dim = 20  # Each word → 20 numbers
learning_rate = 0.05
num_epochs = 300

model = SkipGramModel(vocab_size, embedding_dim)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.BCEWithLogitsLoss()  # Binary classification loss

print(f"\n🏗️  Model Architecture:")
print(f"  Vocabulary size: {vocab_size}")
print(f"  Embedding dimensions: {embedding_dim}")
print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================================
# PART 4: Train the Model
# ============================================================================

print(f"\n🏋️  Training Skip-gram Model...")
print(f"  Epochs: {num_epochs}")
print(f"  Learning rate: {learning_rate}")

# Convert training pairs to tensors
center_words = torch.LongTensor([pair[0] for pair in training_pairs])
context_words = torch.LongTensor([pair[1] for pair in training_pairs])
labels = torch.ones(len(training_pairs))  # All pairs are positive examples

# Training loop
losses = []
for epoch in range(num_epochs):
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    scores = model(center_words, context_words)
    loss = criterion(scores, labels)
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    losses.append(loss.item())
    
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

print("  ✅ Training complete!")

# Plot training loss
plt.figure(figsize=(10, 4))
plt.plot(losses)
plt.title('Training Loss Over Time')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('embedding_training_loss.png', dpi=150, bbox_inches='tight')
print("\n📊 Saved training loss plot to 'embedding_training_loss.png'")

# ============================================================================
# PART 5: Explore the Learned Embeddings
# ============================================================================

# Extract embeddings
embeddings = model.get_embeddings().numpy()

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

def find_similar_words(word, word_to_idx, idx_to_word, embeddings, top_k=5):
    """Find the most similar words to a given word"""
    if word not in word_to_idx:
        return []
    
    word_idx = word_to_idx[word]
    word_embedding = embeddings[word_idx]
    
    similarities = []
    for idx, embedding in enumerate(embeddings):
        if idx != word_idx:  # Don't compare with itself
            sim = cosine_similarity(word_embedding, embedding)
            similarities.append((idx, sim))
    
    # Sort by similarity (highest first)
    similarities.sort(key=lambda x: x[1], reverse=True)
    
    # Return top k
    return [(idx_to_word[idx], sim) for idx, sim in similarities[:top_k]]

print(f"\n🔍 Finding Similar Words:")
print("=" * 60)

test_words = ['cat', 'king', 'man', 'small']
for word in test_words:
    if word in word_to_idx:
        similar = find_similar_words(word, word_to_idx, idx_to_word, embeddings, top_k=3)
        print(f"\n  Words similar to '{word}':")
        for sim_word, score in similar:
            print(f"    {sim_word}: {score:.3f}")

# ============================================================================
# PART 6: Word Analogies (The Magic!)
# ============================================================================

def solve_analogy(word_a, word_b, word_c, word_to_idx, idx_to_word, embeddings, top_k=3):
    """
    Solve analogies: word_a - word_b + word_c = ?
    Example: king - man + woman = queen
    """
    # Check if words exist
    if not all(w in word_to_idx for w in [word_a, word_b, word_c]):
        return []
    
    # Get embeddings
    vec_a = embeddings[word_to_idx[word_a]]
    vec_b = embeddings[word_to_idx[word_b]]
    vec_c = embeddings[word_to_idx[word_c]]
    
    # Vector arithmetic: a - b + c
    target_vector = vec_a - vec_b + vec_c
    
    # Find closest words to target_vector
    similarities = []
    exclude_indices = {word_to_idx[w] for w in [word_a, word_b, word_c]}
    
    for idx, embedding in enumerate(embeddings):
        if idx not in exclude_indices:
            sim = cosine_similarity(target_vector, embedding)
            similarities.append((idx, sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [(idx_to_word[idx], sim) for idx, sim in similarities[:top_k]]

print(f"\n🧮 Word Analogy Testing:")
print("=" * 60)

analogies = [
    ('king', 'man', 'woman'),
    ('cat', 'small', 'dog'),
    ('prince', 'man', 'woman'),
]

for word_a, word_b, word_c in analogies:
    if all(w in word_to_idx for w in [word_a, word_b, word_c]):
        results = solve_analogy(word_a, word_b, word_c, word_to_idx, idx_to_word, embeddings)
        print(f"\n  {word_a} - {word_b} + {word_c} = ?")
        print(f"  Top predictions:")
        for word, score in results[:3]:
            print(f"    {word}: {score:.3f}")

# ============================================================================
# PART 7: Visualize Embeddings in 2D
# ============================================================================

print(f"\n📊 Visualizing Embeddings...")

# Use PCA to reduce from 20D to 2D
pca = PCA(n_components=2)
embeddings_2d = pca.fit_transform(embeddings)

# Plot
plt.figure(figsize=(14, 10))
plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.3, s=100)

# Add labels for each word
for idx, word in idx_to_word.items():
    x, y = embeddings_2d[idx]
    plt.annotate(word, (x, y), fontsize=10, alpha=0.8)

plt.title('Word Embeddings Visualized in 2D (via PCA)', fontsize=14, fontweight='bold')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('word_embeddings_2d.png', dpi=150, bbox_inches='tight')
print("  ✅ Saved visualization to 'word_embeddings_2d.png'")

# ============================================================================
# PART 8: Summary and Insights
# ============================================================================

print("\n" + "=" * 60)
print("🎓 SUMMARY: What We Learned")
print("=" * 60)

print(f"""
1. ✅ Built vocabulary from {len(corpus)} sentences
2. ✅ Generated {len(training_pairs)} training pairs with Skip-gram
3. ✅ Trained {embedding_dim}D embeddings for {vocab_size} words
4. ✅ Found similar words using cosine similarity
5. ✅ Solved word analogies with vector arithmetic
6. ✅ Visualized high-dimensional embeddings in 2D

🎯 Key Insight:
The model learned word relationships AUTOMATICALLY just from
seeing which words appear near each other in sentences!

- Similar words (cat/dog) have similar embeddings
- Relationships (king/queen) form directions in space
- We can do math with concepts using vector arithmetic

🚀 What's Next:
- More data → better embeddings
- Bigger models → capture subtle meanings
- Pre-trained embeddings → use GloVe, fastText (next session!)
- Context-aware embeddings → BERT, GPT (future sessions!)
""")

print("=" * 60)
print("🎉 Congratulations! You've built word embeddings from scratch!")
print("=" * 60)