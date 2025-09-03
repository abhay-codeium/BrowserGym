import gymnasium as gym
import re
import browsergym.core
from browsergym.utils.obs import flatten_axtree_to_str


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


if __name__ == "__main__":
    env = gym.make(
        "browsergym/openended",
        task_kwargs={"start_url": "https://www.google.com/"},
        wait_for_user_message=False,
    )
    obs, info = env.reset()

    action0 = 'goto("https://arxiv.org/abs/1706.03762")'
    obs, reward, terminated, truncated, info = env.step(action0)
    print(obs["url"])

    action1 = "noop(2000)"
    obs, reward, terminated, truncated, info = env.step(action1)
    print(obs["url"])

    select = find_matching_anchor(
        flatten_axtree_to_str(
            obs["axtree_object"],
            extra_properties=obs["extra_element_properties"],
            with_clickable=True,
            filter_visible_only=True,
        ),
        "view pdf",
    )

    action2 = f"click({repr(select)})"
    print(action2)
    obs, reward, terminated, truncated, info = env.step(action2)
    print(obs["url"])

    env.close()
