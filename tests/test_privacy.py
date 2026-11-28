"""Unit tests for social media privacy scrubbing and spam filtering."""

from stock_advisor.utils.privacy import is_spam_cashtag_post, scrub_social_text


def test_scrub_removes_handles_urls_and_rt() -> None:
    raw = "RT @TraderJoe99: Bullish on $aapl &amp; $msft ahead of earnings! https://t.co/abc123 @friend"
    cleaned = scrub_social_text(raw)
    assert "@" not in cleaned
    assert "http" not in cleaned
    assert "RT" not in cleaned
    assert "$AAPL" in cleaned
    assert "$MSFT" in cleaned
    assert "&" in cleaned and "&amp;" not in cleaned


def test_spam_cashtag_filter() -> None:
    normal = "Watching $AAPL and $NVDA volume today."
    spam = "Hot picks: $AAPL $MSFT $NVDA $GOOG $AMZN $TSLA $META"
    assert not is_spam_cashtag_post(normal)
    assert is_spam_cashtag_post(spam)
    assert is_spam_cashtag_post("")
