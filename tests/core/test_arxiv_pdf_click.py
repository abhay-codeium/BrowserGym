import gymnasium as gym
import pytest
import re
from browsergym.utils.obs import flatten_axtree_to_str
import browsergym.core


def parse_content_to_elements(content: str):
    """Parse the observation content into a dictionary mapping anchors to their descriptions"""
    elements = {}
    current_anchor = None
    description_lines = []

    for line in content.split("\n"):
        line = line.strip()
        if not line:
            continue

        anchor_match = re.match(r"\[(\d+)\](.*)", line)
        if anchor_match:
            if current_anchor and description_lines:
                elements[current_anchor] = " ".join(description_lines)

            current_anchor = anchor_match.group(1)
            description_lines = [anchor_match.group(2).strip()]
        else:
            if current_anchor:
                description_lines.append(line)

    if current_anchor and description_lines:
        elements[current_anchor] = " ".join(description_lines)

    return elements


def find_matching_anchor(content: str, selector: str):
    """Find the anchor ID that matches the given selector description"""
    elements = parse_content_to_elements(content)
    selector = selector.lower().strip()

    for anchor, description in elements.items():
        description = description.lower().strip()
        if selector in description:
            return anchor

    return None


def test_arxiv_pdf_click_functions():
    """Test the helper functions used in arXiv PDF click functionality"""
    sample_content = """
[123] link 'View PDF'
Some description text
[456] button 'Download'
Another description
[789] text 'Some other element'
"""

    elements = parse_content_to_elements(sample_content)
    assert "123" in elements
    assert "456" in elements
    assert "789" in elements
    assert "view pdf" in elements["123"].lower()
    assert "download" in elements["456"].lower()

    anchor = find_matching_anchor(sample_content, "view pdf")
    assert anchor == "123"

    anchor = find_matching_anchor(sample_content, "download")
    assert anchor == "456"

    anchor = find_matching_anchor(sample_content, "nonexistent")
    assert anchor is None


def test_arxiv_pdf_click():
    """Test that the arXiv PDF click functionality works correctly"""
    env = gym.make(
        "browsergym/openended",
        task_kwargs={"start_url": "https://www.google.com/"},
        wait_for_user_message=False,
        headless=True,
        timeout=30000,
    )

    obs, info = env.reset()

    action0 = 'goto("https://arxiv.org/abs/1706.03762")'
    obs, reward, terminated, truncated, info = env.step(action0)

    assert "arxiv.org" in obs["url"]
    assert not obs["last_action_error"]

    action1 = "noop(2000)"
    obs, reward, terminated, truncated, info = env.step(action1)
    assert not obs["last_action_error"]

    axtree_content = flatten_axtree_to_str(
        obs["axtree_object"],
        extra_properties=obs["extra_element_properties"],
        with_clickable=True,
        filter_visible_only=True,
    )

    pdf_patterns = ["view pdf", "pdf", "download pdf"]
    select = None
    for pattern in pdf_patterns:
        select = find_matching_anchor(axtree_content, pattern)
        if select is not None:
            break

    assert select is not None, "Could not find PDF link on arXiv page"

    assert select.isdigit(), f"BID should be numeric string, got: {select}"

    action2 = f"click({repr(select)})"
    assert action2 == f"click('{select}')", "BID should be properly quoted in click action"

    obs, reward, terminated, truncated, info = env.step(action2)

    assert not obs[
        "last_action_error"
    ], f"Click action failed: {obs.get('last_action_error', 'Unknown error')}"

    assert obs["url"] is not None, "URL should still be accessible after click"

    env.close()


if __name__ == "__main__":
    test_arxiv_pdf_click_functions()
    test_arxiv_pdf_click()
