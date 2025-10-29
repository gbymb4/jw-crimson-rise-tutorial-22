# Deep Learning with PyTorch – Session 22
## Word Embeddings: Teaching AI the Meaning of Words

### Session Objective
By the end of this session, you will:

- Understand how computers can learn what words mean
- Discover why "king - man + woman ≈ queen" actually works
- Build embeddings that capture word relationships
- Learn how similar words cluster together in vector space
- Create your first word representation model!

---

### Session Timeline (1 Hour)
| Time | Activity |
|------|----------|
| 0:00-0:05 | 1. Review + Why Embeddings Matter |
| 0:05-0:30 | 2. Guided Example: Your First Word Embeddings |
| 0:30-0:55 | 3. Your Turn: Build Your Own Embedding Model |
| 0:55-1:00 | 4. Explore Word Math & Visualize Relationships! |

---

## The Big Idea (Explained Simply):

### The Problem:
Computers don't understand words - they only understand numbers. How do we convert "cat", "dog", "happy" into something a computer can work with?

**Bad Solution:** Just number them: cat=1, dog=2, happy=3
- Problem: This says "dog is twice as much as cat" which makes no sense!

**Good Solution:** Give each word a list of numbers that captures its *meaning*
- Example: "cat" = [0.8 (animal), 0.9 (pet), 0.1 (size), 0.7 (cute), ...]
- Example: "dog" = [0.9 (animal), 0.95 (pet), 0.3 (size), 0.8 (cute), ...]
- Now "cat" and "dog" are similar because their numbers are close!

### Think of it like this:

**Each word lives in a space** where:
- Similar words are close together (cat near dog, happy near joyful)
- Related concepts have directions (male→female, singular→plural)
- You can do math: king - man + woman = queen!

---

## How Embeddings Learn Meaning:

### The Context Trick:
**"You shall know a word by the company it keeps"** - Linguist J.R. Firth

If we see:
- "The fluffy **cat** sat on the mat"
- "The fluffy **dog** sat on the mat"
- "The small **hamster** sat on the mat"

The AI learns: cat, dog, and hamster appear in similar contexts → they must be similar!

### The Training Game:
```
Given: "The quick brown _____ jumps"
Task: Predict the missing word

If the model guesses "fox" correctly,
it learns what words go with "quick" and "brown"
```

The numbers that help predict context → become the word meanings!

---

## Part 1: Guided Example (25 minutes)

I'll show you step-by-step how to build embeddings that can:

1. Convert words into meaningful number vectors
2. Learn from sentence context
3. Find similar words automatically
4. Do word math (king - man + woman)!

### What You'll Learn:

- How to create an embedding layer in PyTorch
- The Skip-gram approach (predict context from word)
- How to train embeddings from scratch
- Techniques to visualize high-dimensional word vectors
- How to find nearest neighbors in embedding space

---

## Part 2: Your Solo Challenge (25 minutes)

### 12 Practice Tasks (Building Up Complexity):

**Foundation (Tasks 1-4):**
1. Create a vocabulary mapping from a corpus of sentences
2. Build an embedding layer with specified dimensions
3. Generate training pairs (center word, context word)
4. Write the forward pass for Skip-gram prediction

**Training the Model (Tasks 5-8):**
5. Implement the loss function for Skip-gram
6. Write the training loop
7. Track loss over epochs
8. Extract the learned embedding matrix

**Exploring Embeddings (Tasks 9-12):**
9. Find the k-nearest neighbors for a given word
10. Implement word analogy solving (king - man + woman)
11. Reduce embeddings to 2D using PCA or t-SNE
12. Create a visualization showing word clusters

---

## Key Concepts You'll Master:

### 1. Embedding Dimensions
- Each word → vector of N numbers (often 50-300)
- More dimensions = capture more subtle meanings
- But too many → hard to train, needs more data

### 2. Skip-gram Model - The Training Strategy

**The Core Idea:**
We train the model to predict which words appear near each other.

**Step-by-Step Process:**

Given the sentence: **"The quick brown fox jumps"**

1. **Pick a center word**: Let's say "fox"
2. **Define a window**: Look 2 words left and 2 words right
3. **Create training examples**:
   - Input: "fox" → Try to predict: "quick" ✓
   - Input: "fox" → Try to predict: "brown" ✓
   - Input: "fox" → Try to predict: "jumps" ✓

4. **What the network learns**:
   - To predict "quick" from "fox", it adjusts "fox"'s numbers
   - To predict "brown" from "fox", it adjusts again
   - After many examples, "fox"'s numbers capture what appears near it!

**Why This Works:**
- "Fox" and "dog" appear in similar contexts ("quick ___ jumps")
- So they'll get similar number patterns
- Words with similar meanings → similar contexts → similar embeddings!

**The Training Game:**
```
Input:    [fox's embedding vector]
          ↓
Model:    Does math to predict nearby words
          ↓
Output:   Probability for each word in vocabulary
          ("quick": 0.8, "jumps": 0.7, "elephant": 0.01, ...)
          ↓
Loss:     How wrong were we? Adjust fox's numbers!
```

After seeing thousands of examples, "fox" learns the perfect numbers to predict its typical neighbors!

### 3. Cosine Similarity
How to measure if two words are similar:
```
similarity = dot(word1, word2) / (length(word1) * length(word2))

Result between -1 and 1:
  1.0 = identical meaning
  0.0 = unrelated
 -1.0 = opposite meaning
```

### 4. Vector Arithmetic
The magic of embeddings:
```
king - man + woman ≈ queen
Paris - France + Germany ≈ Berlin
walking - walk + swim ≈ swimming
```

Why? Embeddings capture *relationships* as directions in space!

---

## Why This Is Revolutionary:

### What Makes Embeddings Special:

🎯 **Learn meaning from data** - No need to hand-code what words mean!  
🧮 **Mathematical reasoning** - Can do algebra with concepts  
🔍 **Capture relationships** - Automatically finds synonyms, analogies  
📊 **Transfer learning** - Train once, use for many tasks  
🌍 **Works for any language** - The algorithm is universal  

### Real Applications:

- **Search engines** - Find documents even with different words
- **Chatbots** - Understand user intent
- **Translation** - Map between languages
- **Recommendation** - "Users who liked X also liked Y"
- **Spell check** - Find similar words
- **Sentiment analysis** - Understand emotions in text

---

## Common Challenges (And How We'll Handle Them):

### 1. **Rare Words**
Words that appear once or twice don't learn good embeddings
- **Solution:** We'll use minimum frequency thresholds
- **Modern fix:** Subword embeddings (coming in future sessions!)

### 2. **Multiple Meanings**
"Bank" (river) vs "bank" (money) - same word, different meanings
- **Solution:** Context-aware embeddings (BERT-style, later sessions)
- **For now:** Simple embeddings average all meanings

### 3. **Training Time**
Predicting from every word to every other word is slow!
- **Solution:** We'll use negative sampling
- Trick: Only update a few random "negative" examples

---

## From Simple to Advanced:

### Today (Static Embeddings):
- Each word → one fixed vector
- Train once, use everywhere
- Examples: Word2Vec, GloVe, fastText

### Future Sessions:
- **Context-aware** - "bank" has different vectors in different sentences
- **Subword models** - Handle misspellings and rare words
- **Multilingual** - Embed multiple languages in same space

But you need to understand today's lesson to appreciate those advances!

---

## Success Means:

By the end, you should be able to:

✅ Explain why word embeddings are better than one-hot encoding  
✅ Build a Skip-gram model in PyTorch  
✅ Train embeddings from a text corpus  
✅ Find similar words using cosine similarity  
✅ Solve word analogies with vector arithmetic  
✅ Visualize embeddings in 2D space  

---

## The Power You'll Have:

After this session, you'll understand the foundation behind:

- Modern search engines
- Language translation systems
- Chatbots and virtual assistants
- Recommendation algorithms
- Text classification systems

And you'll be able to train your own embeddings from scratch!

---

## Mind-Blowing Fact:

When researchers first discovered that "king - man + woman = queen" worked with learned embeddings, it shocked the AI community. **The model learned gender relationships just from reading text** - nobody programmed that rule!

This same principle lets AI learn:
- Country-capital relationships
- Verb tenses
- Comparative/superlative forms
- Semantic categories

All automatically, just from observing word patterns. That's the power you're learning today! 🚀

---

## Remember:

Word embeddings were a breakthrough that revolutionized NLP in the 2010s. Everything modern (ChatGPT, translation, search) builds on this foundation. 

If you can build and understand embeddings in middle school, you're grasping concepts that many professional programmers don't fully understand!

Let's turn words into math and teach AI what language means! 💬➡️🔢