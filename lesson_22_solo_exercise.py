# -*- coding: utf-8 -*-
"""
Created on Wed Oct 29 16:49:15 2025

@author: taske
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

torch.manual_seed(123)
np.random.seed(123)

print("=" * 70)
print("YOUR WORD EMBEDDINGS CHALLENGE: 12 Tasks")
print("=" * 70)

# Sample corpus - you can expand this!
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


# ============================================================================
# TASK 1: Build Vocabulary (Foundation)
# ============================================================================
print("\n📝 TASK 1: Build Vocabulary")
print("-" * 70)

def build_vocabulary(sentences, min_frequency=2):
    """
    Create word-to-index and index-to-word mappings from sentences.
    Only include words that appear at least min_frequency times.
    
    TODO: Implement this function
    Hints:
    - Split each sentence into words
    - Count how many times each word appears
    - Filter out words below min_frequency
    - Create bidirectional mappings (word<->index)
    
    Returns:
        word_to_idx: dict mapping word -> integer
        idx_to_word: dict mapping integer -> word
        word_counts: Counter object with word frequencies
    """
    # TODO: Your code here
    word_to_idx = {}
    idx_to_word = {}
    word_counts = Counter()
    
    # TODO: Implement vocabulary building
    
    return word_to_idx, idx_to_word, word_counts

# Test your function
word_to_idx, idx_to_word, word_counts = build_vocabulary(corpus, min_frequency=2)
print(f"✓ Vocabulary size: {len(word_to_idx)}")
print(f"✓ Sample words: {list(word_to_idx.keys())[:5]}")

# ============================================================================
# TASK 2: Create Embedding Layer
# ============================================================================
print("\n📝 TASK 2: Create Embedding Layer")
print("-" * 70)

class WordEmbedding(nn.Module):
    """
    Neural network module that converts word indices to dense vectors.
    
    TODO: Implement this class
    Hints:
    - Use nn.Embedding for the main embedding layer
    - You might want separate embeddings for center and context words
    - Initialize weights with small random values (uniform between -0.1 and 0.1)
    """
    
    def __init__(self, vocab_size, embedding_dim):
        super(WordEmbedding, self).__init__()
        # TODO: Create embedding layer(s)
        # Hint: You need embeddings for both center and context words
        pass
    
    def forward(self, center_indices, context_indices):
        """
        Calculate similarity scores between center and context words.
        
        TODO: Implement forward pass
        Hints:
        - Get embeddings for both center and context words
        - Calculate dot product (element-wise multiply then sum)
        - Return a single score for each pair
        """
        # TODO: Your code here
        pass
    
    def get_word_embeddings(self):
        """Return the learned embeddings (just the center ones)"""
        # TODO: Return the center word embedding weights
        pass

# Test your model
vocab_size = len(word_to_idx)
embedding_dim = 30  # Try different sizes!
model = WordEmbedding(vocab_size, embedding_dim)
print(f"✓ Model created with {vocab_size} words, {embedding_dim} dimensions")

# ============================================================================
# TASK 3: Generate Training Pairs
# ============================================================================
print("\n📝 TASK 3: Generate Skip-gram Training Pairs")
print("-" * 70)

def create_skipgram_pairs(sentences, word_to_idx, window_size=2):
    """
    Generate (center_word, context_word) pairs for Skip-gram training.
    
    For each word in a sentence, pair it with words within window_size.
    
    TODO: Implement this function
    Hints:
    - For each sentence, convert words to indices
    - For each position, look at words before and after (within window)
    - Create pairs: (center_word_idx, context_word_idx)
    - Don't pair a word with itself!
    
    Example: "cat sits on mat" with window=2
        "sits" pairs with: "cat", "on", "mat"
        "cat" pairs with: "sits", "on"
    
    Returns:
        List of tuples: [(center_idx, context_idx), ...]
    """
    # TODO: Your code here
    training_pairs = []
    
    # TODO: Implement pair generation
    
    return training_pairs

# Test your function
pairs = create_skipgram_pairs(corpus, word_to_idx, window_size=2)
print(f"✓ Generated {len(pairs)} training pairs")
if len(pairs) > 0:
    center, context = pairs[0]
    print(f"✓ Example: '{idx_to_word[center]}' -> '{idx_to_word[context]}'")

# ============================================================================
# TASK 4: Setup Training
# ============================================================================
print("\n📝 TASK 4: Prepare for Training")
print("-" * 70)

"""
TODO: Complete the training setup
Hints:
- Convert training pairs to PyTorch tensors (use torch.LongTensor)
- Create labels (all 1s since these are positive examples)
- Setup optimizer (Adam works well)
- Setup loss function (BCEWithLogitsLoss for binary classification)
"""

# TODO: Convert pairs to tensors
center_words = None  # TODO
context_words = None  # TODO
labels = None  # TODO: All ones

# TODO: Setup optimizer and loss
optimizer = None  # TODO: Use Adam
criterion = None  # TODO: Use BCEWithLogitsLoss

print("✓ Training data prepared")
print("✓ Optimizer and loss function ready")

# ============================================================================
# TASK 5: Implement Training Loop
# ============================================================================
print("\n📝 TASK 5: Write the Training Loop")
print("-" * 70)

"""
TODO: Implement the training loop
Hints:
- Loop for num_epochs
- Zero gradients
- Forward pass: get predictions
- Calculate loss
- Backward pass
- Optimizer step
- Track loss for plotting
"""

num_epochs = 500
losses = []

# TODO: Implement training loop here
print("Training...")
for epoch in range(num_epochs):
    # TODO: Your training code here
    pass
    
    # Print progress every 100 epochs
    if (epoch + 1) % 100 == 0:
        pass  # TODO: Print epoch and loss

print("✓ Training complete!")

# ============================================================================
# TASK 6: Plot Training Progress
# ============================================================================
print("\n📝 TASK 6: Visualize Training Loss")
print("-" * 70)

"""
TODO: Plot the training loss over time
Hints:
- Use matplotlib to create a line plot
- X-axis: epoch number
- Y-axis: loss value
- Add title, labels, and grid
"""

# TODO: Create plot of losses
plt.figure(figsize=(10, 5))
# TODO: Your plotting code here
# plt.plot(...)
# plt.title(...)
# plt.xlabel(...)
# plt.ylabel(...)
# plt.grid(...)
# plt.savefig('my_training_loss.png')

print("✓ Plot saved!")

# ============================================================================
# TASK 7: Calculate Cosine Similarity
# ============================================================================
print("\n📝 TASK 7: Implement Cosine Similarity")
print("-" * 70)

def calculate_cosine_similarity(vector1, vector2):
    """
    Calculate cosine similarity between two vectors.
    
    TODO: Implement this function
    Hints:
    - Cosine similarity = dot(v1, v2) / (||v1|| * ||v2||)
    - Use numpy: np.dot() for dot product
    - Use np.linalg.norm() for vector magnitude
    
    Returns:
        Float between -1 and 1 (1 = identical, 0 = unrelated, -1 = opposite)
    """
    # TODO: Your code here
    pass

# Test with sample vectors
test_vec1 = np.array([1, 0, 1])
test_vec2 = np.array([1, 0, 0])
sim = calculate_cosine_similarity(test_vec1, test_vec2)
print(f"✓ Test similarity: {sim:.3f}")

# ============================================================================
# TASK 8: Find Similar Words
# ============================================================================
print("\n📝 TASK 8: Find Most Similar Words")
print("-" * 70)

def find_most_similar(target_word, embeddings_matrix, word_to_idx, 
                      idx_to_word, top_k=5):
    """
    Find the k most similar words to target_word.
    
    TODO: Implement this function
    Hints:
    - Get the embedding for target_word
    - Calculate similarity with all other words
    - Sort by similarity (highest first)
    - Return top k words (excluding the target word itself)
    
    Returns:
        List of tuples: [(word, similarity_score), ...]
    """
    # TODO: Your code here
    pass

# Test your function
embeddings = model.get_word_embeddings().detach().numpy()
test_word = "cat"  # Change this!
# similar_words = find_most_similar(test_word, embeddings, word_to_idx, idx_to_word)
# print(f"✓ Words similar to '{test_word}':")
# for word, score in similar_words:
#     print(f"  {word}: {score:.3f}")

# ============================================================================
# TASK 9: Solve Word Analogies
# ============================================================================
print("\n📝 TASK 9: Implement Analogy Solver")
print("-" * 70)

def solve_word_analogy(word_a, word_b, word_c, embeddings_matrix,
                       word_to_idx, idx_to_word, top_k=3):
    """
    Solve analogies: word_a - word_b + word_c = ?
    Example: king - man + woman = queen
    
    TODO: Implement this function
    Hints:
    - Get embeddings for a, b, c
    - Calculate: vec_a - vec_b + vec_c = target_vector
    - Find words closest to target_vector
    - Exclude a, b, c from results
    
    Returns:
        List of tuples: [(word, similarity), ...]
    """
    # TODO: Your code here
    pass

# Test your analogy solver
# result = solve_word_analogy('king', 'man', 'woman', embeddings, 
#                             word_to_idx, idx_to_word)
# print("✓ king - man + woman = ?")
# for word, score in result:
#     print(f"  {word}: {score:.3f}")

# ============================================================================
# TASK 10: Reduce Dimensionality with PCA
# ============================================================================
print("\n📝 TASK 10: Project Embeddings to 2D with PCA")
print("-" * 70)

"""
TODO: Use PCA to reduce embeddings from high-D to 2D
Hints:
- Import: from sklearn.decomposition import PCA
- Create PCA object: pca = PCA(n_components=2)
- Fit and transform: embeddings_2d = pca.fit_transform(embeddings)
"""

# TODO: Apply PCA
embeddings_2d_pca = None  # TODO: Use PCA here

print("✓ Reduced embeddings to 2D with PCA")

# ============================================================================
# TASK 11: Alternative - Use t-SNE
# ============================================================================
print("\n📝 TASK 11: Try t-SNE for Visualization")
print("-" * 70)

"""
TODO: Use t-SNE as an alternative to PCA
Hints:
- Import: from sklearn.manifold import TSNE
- Create TSNE object: tsne = TSNE(n_components=2, random_state=42)
- Fit and transform: embeddings_2d = tsne.fit_transform(embeddings)
- t-SNE is slower but often shows clusters better
"""

# TODO: Apply t-SNE
embeddings_2d_tsne = None  # TODO: Use t-SNE here

print("✓ Reduced embeddings to 2D with t-SNE")

# ============================================================================
# TASK 12: Visualize Embeddings
# ============================================================================
print("\n📝 TASK 12: Create Beautiful Embedding Visualization")
print("-" * 70)

"""
TODO: Create a scatter plot of word embeddings
Hints:
- Plot points for each word
- Add text labels showing the actual words
- Use different colors for different word types if you want
- Make it pretty! (title, labels, grid, etc.)
"""

# TODO: Create visualization
plt.figure(figsize=(14, 10))
# TODO: Your plotting code here
# - plt.scatter() for points
# - plt.annotate() for word labels
# - Add title, labels, grid
# plt.savefig('my_word_embeddings.png')

print("✓ Visualization saved!")

# ============================================================================
# BONUS CHALLENGES (Optional)
# ============================================================================
print("\n" + "=" * 70)
print("🌟 BONUS CHALLENGES (If you finish early!)")
print("=" * 70)

"""
BONUS 1: Negative Sampling
- Current code uses only positive pairs (words that appear together)
- Add negative pairs (random words that don't appear together)
- This speeds up training and improves embeddings!

BONUS 2: Subsampling Frequent Words
- Words like "the", "a", "is" appear too often
- They don't add much meaning
- Implement subsampling to reduce their frequency

BONUS 3: Handle Out-of-Vocabulary Words
- What if someone asks about a word not in training data?
- Implement a fallback strategy (use <UNK> token, average neighbors, etc.)

BONUS 4: Load Pre-trained Embeddings
- Try loading GloVe or fastText embeddings
- Compare with your trained embeddings
- See how much data the pre-trained models used!

BONUS 5: Word Embedding Arithmetic
- Create a function that lets users do creative word math
- Examples: "paris - france + japan = ?"
- Make it interactive and fun!
"""

print("\n" + "=" * 70)
print("🎯 YOUR RESULTS WILL VARY FROM THE EXAMPLE!")
print("That's expected - you're using different random initialization,")
print("potentially different hyperparameters, and learning from scratch!")
print("=" * 70)

print("""
🎓 After completing these tasks, you should be able to:
  ✅ Build a vocabulary from text
  ✅ Generate Skip-gram training pairs
  ✅ Train word embeddings from scratch
  ✅ Find similar words using cosine similarity
  ✅ Solve analogies with vector arithmetic
  ✅ Visualize high-dimensional data in 2D
  
🚀 You're now ready to explore:
  - Pre-trained embeddings (GloVe, fastText)
  - Subword embeddings
  - Contextual embeddings (BERT, GPT)
  
Keep experimenting and have fun! 💬➡️🔢
""")