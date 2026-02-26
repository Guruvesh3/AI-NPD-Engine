import os
import requests
from dotenv import load_dotenv
from supabase import create_client, Client
from google import genai

# ==========================================
# 1. INITIALIZATION & AUTHENTICATION
# ==========================================
load_dotenv()
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not all([SUPABASE_URL, SUPABASE_KEY, GEMINI_API_KEY]):
    print("🚨 Missing API keys in .env file!")
    exit()

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
ai_client = genai.Client(api_key=GEMINI_API_KEY)

# ==========================================
# 2. REDDIT SCRAPER (No API Key Required)
# ==========================================
def scrape_reddit(subreddit: str, limit: int = 20):
    # The .json trick bypasses the API completely
    url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit={limit}"
    
    # We must fake a browser User-Agent so Reddit doesn't block us
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }
    
    print(f"🕵️ Scraping r/{subreddit}...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        print(f"❌ Failed to get data. Status Code: {response.status_code}")
        return []
        
    data = response.json()
    posts = []
    
    for child in data['data']['children']:
        post = child['data']
        # We only want posts with actual text to analyze, ignore pure image posts
        if post.get('selftext'): 
            posts.append({
                'subreddit': subreddit,
                'title': post.get('title', ''),
                'content': post.get('selftext', ''),
                'author': post.get('author', ''),
                'score': post.get('score', 0),
                'post_url': f"https://reddit.com{post.get('permalink', '')}"
            })
    return posts

# ==========================================
# 3. MAIN WORKFLOW (Extract, Embed, Load)
# ==========================================
def main():
    # Swapped the dead subreddit for 'tressless' (the biggest hair loss community)
    target_subreddits = ["IndianSkincareAddicts", "tressless"]
    
    for sub in target_subreddits:
        posts = scrape_reddit(sub, limit=20) 
        print(f"Found {len(posts)} text posts in r/{sub}.")
        
        for post in posts:
            print(f"🧠 Generating embedding for: {post['title'][:40]}...")
            
            # Combine Title and Content so the AI gets the full context
            combined_text = f"Title: {post['title']}\nContent: {post['content']}"
            
            try:
                # 1. Generate the math vector using the BRAND NEW Gemini model
                response = ai_client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=combined_text
                )
                
                # 2. Add the vector to our data payload
                post['embedding'] = response.embeddings[0].values
                
                # 3. Push directly to Supabase
                supabase.table('reddit_posts').insert(post).execute()
                print("✅ Saved to Supabase!")
                
            except Exception as e:
                print(f"⚠️ Error processing post: {e}")

if __name__ == "__main__":
    main()