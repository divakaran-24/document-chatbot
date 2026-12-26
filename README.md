# Document chatbot

A web page that answers questions about a PDF and shows the page where it found each answer.
If the answer is not in the document, it says "I don't know from this document."

It opens with `my_project.pdf`, which describes this project. You can also upload your own PDF.

## How it works

1. pypdf reads the text of each page.
2. The text is split into chunks of up to 500 characters.
3. Chroma finds the 6 chunks closest in meaning to the question.
4. Gemini (`gemini-3.5-flash-lite`) answers from those chunks only.
5. If the answer is not found, the question is reworded and searched once more.

The web page is made with Streamlit.

## Limits

- It knows only the open document. It does not search the internet.
- It reads text only, not pictures or scanned pages.
- It can make mistakes, so check the page number.
- Uploaded text goes to Gemini. On the free tier, Google may use it to improve its products, so don't upload private files.
- Uploads: up to 5 MB and 40 pages. Questions: 15 per visit and 100 per day for everyone together.

## Cost

One question uses 1 AI call, or 3 if it has to search again. It runs on Gemini's free tier, so it costs nothing now.
On the paid tier I estimate less than $0.01 per question.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
**Try it live:** https://diva-chatbot.streamlit.app
```

Set your Gemini key as an environment variable called `GEMINI_API_KEY`. Never put it in the code.
