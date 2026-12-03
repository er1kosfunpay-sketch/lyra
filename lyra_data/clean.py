import re, html, hashlib

def clean_text(text):
    if not isinstance(text,str): return ""
    text=html.unescape(text); text=re.sub(r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>"," ",text,flags=re.I|re.S)
    text=re.sub(r"<[^>]+>"," ",text); text=text.replace("\x00"," "); text=re.sub(r"https?://\S+|www\.\S+"," ",text)
    text=re.sub(r"[\t\r\f\v ]+"," ",text); text=re.sub(r"\n{3,}","\n\n",text).strip()
    return text

def acceptable(text,min_chars=200):
    if len(text)<min_chars: return False
    letters=sum(ch.isalpha() for ch in text)
    return letters/max(1,len(text))>0.45 and len(set(text))/max(1,len(text))>0.02

def is_mostly_russian(text,minimum_cyrillic_ratio=0.25):
    letters=[c for c in text if c.isalpha()]
    if not letters: return False
    return sum("\u0400"<=c<="\u04ff" for c in letters)/len(letters)>=minimum_cyrillic_ratio

def fingerprint(text): return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
