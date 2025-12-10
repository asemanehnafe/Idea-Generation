import pickle
from datetime import datetime
import re
import pickle
import requests
from bs4 import BeautifulSoup
import difflib
import time

def similarity(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() * 100

def extract_arxiv_id_from_url(url):
    match = re.search(r'arxiv\.org/(abs|pdf)/(\d+\.\d+)', url)
    return match.group(2) if match else None

def search_arxiv_id_by_title(title):
    search_url = f"https://arxiv.org/search/?query={title.replace(' ', '+')}&searchtype=title"
    r = requests.get(search_url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(r.text, "html.parser")
    first_result = soup.find("li", class_="arxiv-result")
    if not first_result:
        return None
    result_title = first_result.find("p", class_="title").get_text(strip=True)
    score = similarity(title.lower(), result_title.lower())
    if score < 90:  # Skip if title doesn't match well
        return None
    link = first_result.find("p", class_="list-title").find("a")["href"]
    return extract_arxiv_id_from_url(link)

def get_first_version_date(arxiv_id):
    abs_url = f"https://arxiv.org/abs/{arxiv_id}"
    print(abs_url)
    r = requests.get(abs_url, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(r.text, "html.parser")
    history_div = soup.find("div", class_="submission-history")
    v1_tag = None
    for strong in history_div.find_all("strong"):
        if "[v1]" in strong.get_text():
            v1_tag = strong
            break
    if not v1_tag:
        return None
    date_text = v1_tag.next_sibling.strip()
   
    clean_text = re.sub(r"\s*\(.*?\)", "", date_text)
    dt = datetime.strptime(clean_text, "%a, %d %b %Y %H:%M:%S %Z")
    return dt

# --- Load your data ---
file_path = ".\\combined_data.pkl"
with open(file_path, "rb") as f:
    papers = pickle.load(f)

for i , paper in enumerate(papers):
    try:
        arxiv_id = search_arxiv_id_by_title(paper["Title"])
        if arxiv_id:
            paper["arxiv_first_version_date"] = get_first_version_date(arxiv_id)
            print(paper["Title"],"\n", paper["arxiv_first_version_date"])
            print("--------------------")
        else:
            paper["arxiv_first_version"] = None
        time.sleep(1)  # avoid being blocked

        if i % 10 == 0:
            with open("papers_with_arxiv_dates.pkl", "wb") as f:
                pickle.dump(papers, f)
            print(f"Progress saved after {i} records.")
    except Exception as e:
        # Print which paper failed and why
        print(f"Error with paper: {paper.get('Title', 'UNKNOWN TITLE')} -> {e}")
        continue

# --- Save updated dataset ---
with open("papers_with_arxiv_dates_final.pkl", "wb") as f:
    pickle.dump(papers, f)




# file_path = ".\\papers_with_arxiv_dates_final.pkl"
# with open(file_path, "rb") as f:
#     papers = pickle.load(f)

# cutoff_date = datetime(2024, 9, 1)  # 1st September 2024

# after_cutoff = [
#     paper
#     for paper in papers
#     if paper.get("arxiv_first_version_date")  # has a date
#     and paper["arxiv_first_version_date"] > cutoff_date
# ]

# # Save to new pickle file
# with open("papers_after_sept2024.pkl", "wb") as f:
#     pickle.dump(after_cutoff, f)

# print(f"Saved {len(after_cutoff)} papers to papers_after_sept2024.pkl")
