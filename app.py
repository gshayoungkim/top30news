from flask import Flask, render_template, request, redirect
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
from wordcloud import WordCloud
import matplotlib
matplotlib.use('Agg')  # GUI 없이 백그라운드에서 실행
import matplotlib.pyplot as plt
from datetime import datetime

app = Flask(__name__)

def create_wordcloud():
    url = "https://www.yna.co.kr/theme/headlines-history?site=footer_theme_headlines"
    res = requests.get(url)
    bs = BeautifulSoup(res.text, "html.parser")
    
    titles = [tag.get_text(strip=True) for tag in bs.find_all("span", class_="title01")]
    
    vectorizer = CountVectorizer(token_pattern=r"(?u)\b\w\w+\b")
    X = vectorizer.fit_transform(titles)
    word_counts = X.toarray().sum(axis=0)
    vocab = vectorizer.get_feature_names_out()
    
    freq_df = pd.DataFrame({"word": vocab, "freq": word_counts})
    
    # ✅ 불용어 리스트 - 먼저 필터링!
    stopwords = ["의혹", "확정", "논란", "기자", "대한", "고가", "경고", "기여", "25년"]
    freq_df_filtered = freq_df[~freq_df["word"].isin(stopwords)]
    
    # ✅ 필터링된 데이터에서 top30 추출
    top30 = freq_df_filtered.sort_values("freq", ascending=False).head(30)
    freq_dict = dict(zip(top30["word"], top30["freq"]))
    
    # 워드클라우드 생성
    font_path = "/home/hykim/fonts/Cafe24Oneprettynight-v2.0.ttf"
    wc = WordCloud(
        font_path=font_path,
        background_color="white",
        width=1200,
        height=800
    ).generate_from_frequencies(freq_dict)
    
    # 이미지 저장
    plt.figure(figsize=(15, 10))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.savefig('static/wordcloud.png', bbox_inches='tight', dpi=100, pad_inches=0)
    plt.close()
    
    # ✅ 필터링된 Top 30 키워드 리스트 반환
    return top30.to_dict('records')

@app.route('/')
def index():
    top_keywords = create_wordcloud()
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M')
    return render_template('index.html', 
                         keywords=top_keywords,
                         update_time=current_time)

@app.route('/search', methods=['POST'])
def search():
    keyword = request.form.get('keyword', '').strip()
    if keyword:
        search_url = f"https://www.yna.co.kr/search/index?query={keyword}"
        return redirect(search_url)
    return redirect('/')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
