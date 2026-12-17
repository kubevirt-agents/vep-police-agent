"""GitHub GraphQL client for Project V2 board queries and mutations.

Provides functions to query kubevirt GitHub Project V2 boards and extract
VEP metadata including status, priority, dates, and other custom fields.
Also supports writing field values back to the board via GraphQL mutations.

Inspired by vladikr/vepMonitoring project.
"""

import os
from typing import Any

import requests

from services.utils import log

# GitHub GraphQL API endpoint
GRAPHQL_API_URL = "https://api.github.com/graphql"
REST_API_URL = "https://api.github.com"

# Hardcoded repository names
ENHANCEMENTS_REPO = "kubevirt/enhancements"

# GraphQL query to list all projects for an organization
_LIST_PROJECTS_QUERY = """
query($orgName: String!, $cursor: String) {
  organization(login: $orgName) {
    projectsV2(first: 20, after: $cursor) {
      nodes {
        id
        number
        title
      }
      pageInfo {
        hasNextPage
        endCursor
      }
    }
  }
}
"""

# GraphQL query to fetch all items from a Project V2 board with ALL field types.
# Issue items also carry their labels, assignees, author, updatedAt and the
# last comments - owner intent for scope decisions lives in those comments.
# Items page at 25 because the nested comment connection raises the page cost.
_PROJECT_BOARD_QUERY = """
query($orgName: String!, $projectNumber: Int!, $cursor: String) {
  organization(login: $orgName) {
    projectV2(number: $projectNumber) {
      title
      items(first: 25, after: $cursor) {
        nodes {
          id
          content {
            __typename
            ... on Issue {
              number
              title
              url
              state
              body
              updatedAt
              author {
                login
              }
              assignees(first: 10) {
                nodes {
                  login
                }
              }
              labels(first: 20) {
                nodes {
                  name
                }
              }
              comments(last: 30) {
                nodes {
                  author {
                    login
                  }
                  body
                  createdAt
                }
              }
              repository {
                nameWithOwner
              }
            }
            ... on PullRequest {
              number
              title
              url
              state
              body
              repository {
                nameWithOwner
              }
            }
          }
          fieldValues(first: 50) {
            nodes {
              __typename
              ... on ProjectV2ItemFieldSingleSelectValue {
                name
                field {
                  ... on ProjectV2SingleSelectField {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldTextValue {
                text
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldDateValue {
                date
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldNumberValue {
                number
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldIterationValue {
                title
                startDate
                duration
                field {
                  ... on ProjectV2IterationField {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldLabelValue {
                labels(first: 10) {
                  nodes {
                    name
                  }
                }
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldMilestoneValue {
                milestone {
                  title
                  dueOn
                }
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
              ... on ProjectV2ItemFieldRepositoryValue {
                repository {
                  nameWithOwner
                }
                field {
                  ... on ProjectV2Field {
                    name
                  }
                }
              }
            }
          }
        }
        pageInfo {
          hasNextPage
          endCursor
        }
      }
    }
  }
}
"""

# GraphQL query to fetch project node ID and all field definitions
_PROJECT_FIELDS_QUERY = """
query($orgName: String!, $projectNumber: Int!) {
  organization(login: $orgName) {
    projectV2(number: $projectNumber) {
      id
      fields(first: 50) {
        nodes {
          ... on ProjectV2Field {
            id
            name
            dataType
          }
          ... on ProjectV2SingleSelectField {
            id
            name
            dataType
            options { id name }
          }
        }
      }
    }
  }
}
"""

# GraphQL query to fetch grounded conversation data for a single PR: every
# recent review with its body, recent comments with bodies, the labeled-event
# timeline, draft state, labels, author and the commit count. Used to derive
# per-PR state signals (see services.indexer.derive_pr_conversation_signals):
# each reviewer's latest non-COMMENTED review (a change request stands until
# that reviewer approves or it is dismissed - dismissed reviews carry state
# DISMISSED), holds and their placement, and whose turn it is. Runs once per
# candidate PR every cycle, so its requested volume is kept bounded.
_PR_CONVERSATION_QUERY = """
query($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) {
      isDraft
      createdAt
      author { login }
      labels(first: 50) {
        nodes { name }
      }
      reviews(last: 100) {
        nodes {
          author { login }
          state
          submittedAt
          body
        }
      }
      commits(last: 1) {
        totalCount
        nodes {
          commit {
            committedDate
            pushedDate
          }
        }
      }
      comments(last: 30) {
        nodes {
          author { login }
          createdAt
          body
        }
      }
      timelineItems(last: 50, itemTypes: [LABELED_EVENT]) {
        nodes {
          __typename
          ... on LabeledEvent {
            label { name }
            actor { login }
            createdAt
          }
        }
      }
      readyForReview: timelineItems(last: 1, itemTypes: [READY_FOR_REVIEW_EVENT]) {
        nodes {
          __typename
          ... on ReadyForReviewEvent {
            createdAt
          }
        }
      }
      pushes: timelineItems(last: 100, itemTypes: [HEAD_REF_FORCE_PUSHED_EVENT, PULL_REQUEST_COMMIT]) {
        nodes {
          __typename
          ... on HeadRefForcePushedEvent {
            createdAt
          }
          ... on PullRequestCommit {
            commit { committedDate pushedDate }
          }
        }
      }
    }
  }
}
"""

# GraphQL query to list all issues in a repository with the fields the VEP
# index needs. The MCP server's issue search is REST-search rate limited and
# historically truncated, while this connection pages through every issue
# and reports the repository's own totalCount. The sub-issue parent links
# umbrella VEPs to their children at no extra query cost.
_ISSUES_LISTING_QUERY = """
query($owner: String!, $repo: String!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    issues(first: 100, after: $cursor) {
      totalCount
      nodes {
        number
        title
        state
        body
        url
        createdAt
        updatedAt
        author { login }
        assignees(first: 5) { nodes { login } }
        labels(first: 20) { nodes { name } }
        parent { number repository { nameWithOwner } }
      }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

# GraphQL query to list all pull requests in a repository. Unlike the MCP
# tools, it returns labels, isDraft and the changed file paths that PR state
# and cross-VEP attribution need, plus mergedAt for every PR.
_PULL_REQUESTS_LISTING_QUERY = """
query($owner: String!, $repo: String!, $cursor: String) {
  repository(owner: $owner, name: $repo) {
    pullRequests(first: 100, after: $cursor) {
      totalCount
      nodes {
        number
        title
        state
        body
        url
        isDraft
        merged
        mergedAt
        createdAt
        updatedAt
        author { login }
        labels(first: 20) { nodes { name } }
        files(first: 20) { nodes { path } }
        baseRefName
      }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""

# GraphQL search for PRs. The MCP REST search results carry no
# pull_request.merged_at (server 2.2.0), so every PR found that way was
# marked unmerged. GraphQL returns full PullRequest objects, mergedAt
# included. The search index serves at most 1000 results per query, so
# callers must keep each query under that cap or treat the shortfall as an
# incomplete fetch.
_PULL_REQUEST_SEARCH_QUERY = """
query($query: String!, $cursor: String) {
  search(query: $query, type: ISSUE, first: 100, after: $cursor) {
    issueCount
    nodes {
      ... on PullRequest {
        number
        title
        state
        body
        url
        isDraft
        merged
        mergedAt
        createdAt
        updatedAt
        author { login }
        labels(first: 20) { nodes { name } }
        baseRefName
      }
    }
    pageInfo { hasNextPage endCursor }
  }
}
"""

# GraphQL mutation to update a single field value on a project item
_UPDATE_FIELD_MUTATION = """
mutation($projectId: ID!, $itemId: ID!, $fieldId: ID!, $value: ProjectV2FieldValue!) {
  updateProjectV2ItemFieldValue(
    input: { projectId: $projectId, itemId: $itemId, fieldId: $fieldId, value: $value }
  ) {
    projectV2Item { id }
  }
}
"""

# clearProjectV2ItemFieldValue actually unsets the field (no stored value at
# all), unlike updateProjectV2ItemFieldValue with an empty string which sets
# a real (empty) value. Use this for reconciliation-clearing so out-of-scope
# items end up with a genuinely empty field, not a stray empty-string value.
_CLEAR_FIELD_MUTATION = """
mutation($projectId: ID!, $itemId: ID!, $fieldId: ID!) {
  clearProjectV2ItemFieldValue(
    input: { projectId: $projectId, itemId: $itemId, fieldId: $fieldId }
  ) {
    projectV2Item { id }
  }
}
"""

# Module-level cache for field metadata (keyed by project_number)
_field_metadata_cache: dict[int, dict[str, Any]] = {}


def find_project_by_title(
    org_name: str = "kubevirt",
    title_pattern: str = "",
) -> int | None:
    """Find a GitHub Project V2 by title pattern.

    Searches for projects in the organization that match the given title pattern.
    Pattern matching is case-insensitive and checks if all pattern words appear in title.

    Args:
        org_name: GitHub organization name (default: "kubevirt")
        title_pattern: Pattern to match in project title (e.g., "1.9 enhancements tracking")

    Returns:
        Project number if found, None otherwise
    """
    if not title_pattern:
        return None

    log(f"Searching for project matching pattern: '{title_pattern}'", node="graphql")

    pattern_lower = title_pattern.lower()
    pattern_words = pattern_lower.split()

    variables = {
        "orgName": org_name,
        "cursor": None,
    }
    has_next_page = True

    while has_next_page:
        try:
            result = execute_graphql_query(_LIST_PROJECTS_QUERY, variables)
        except Exception as e:
            log(f"GraphQL query failed while searching projects: {e}", node="graphql", level="ERROR")
            return None

        if "errors" in result:
            log(f"GraphQL errors while searching projects: {result['errors']}", node="graphql", level="ERROR")
            return None

        # Use `or {}` instead of default arg — .get() returns None (not the
        # default) when the key exists with a null value, which happens when
        # the GitHub token lacks the 'read:project' scope.
        org = (result.get("data") or {}).get("organization") or {}
        data = org.get("projectsV2") or {}

        if not org.get("projectsV2"):
            log("Cannot read project boards — ensure the GitHub token has 'read:project' scope",
                node="graphql", level="WARNING")
            return None

        for project in data.get("nodes", []):
            if not project:
                continue
            title = project.get("title", "")
            title_lower = title.lower()

            # Check if all pattern words appear in the title
            if all(word in title_lower for word in pattern_words):
                project_num = project.get("number")
                log(f"Found matching project: '{title}' (number: {project_num})", node="graphql")
                return project_num

        page_info = data.get("pageInfo", {})
        has_next_page = page_info.get("hasNextPage", False)
        variables["cursor"] = page_info.get("endCursor")

    log(f"No project found matching pattern: '{title_pattern}'", node="graphql", level="WARNING")
    return None


def _auth_headers() -> dict[str, str]:
    github_token = os.environ.get("GITHUB_TOKEN")
    if not github_token:
        raise ValueError("GITHUB_TOKEN environment variable not set")
    return {"Authorization": f"Bearer {github_token}"}


def execute_graphql_query(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    """Execute a GraphQL query against GitHub API.

    Args:
        query: GraphQL query string
        variables: Variables to pass to the query

    Returns:
        Parsed JSON response

    Raises:
        Exception: If request fails or returns errors
    """
    response = requests.post(
        GRAPHQL_API_URL,
        json={"query": query, "variables": variables},
        headers={**_auth_headers(), "Content-Type": "application/json"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def fetch_merge_base_commit(owner: str, repo: str, base: str, head: str) -> dict[str, Any]:
    """Return the merge-base commit of two refs as the REST API describes it.

    Uses the REST compare endpoint because GraphQL's Comparison type does not
    expose the merge base.

    Raises:
        Exception: If the token is missing or the request fails
    """
    response = requests.get(
        f"{REST_API_URL}/repos/{owner}/{repo}/compare/{base}...{head}",
        params={"per_page": 1},
        headers=_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json().get("merge_base_commit") or {}


def fetch_pr_conversation(owner: str, repo: str, number: int) -> dict[str, Any]:
    """Fetch raw conversation data (reviews, commits, comments, label events,
    draft state, labels, creation and ready-for-review times, push history)
    for one PR.

    This is the raw fetcher only — no derivation/aggregation happens here.
    See `services.indexer.derive_pr_conversation_signals` for the pure function
    that turns this payload into grounded reviewer-sentiment signals.

    Args:
        owner: Repository owner (e.g. "kubevirt")
        repo: Repository name (e.g. "kubevirt")
        number: PR number

    Returns:
        The raw `pullRequest` payload dict, or {} if the PR wasn't found.

    Raises:
        Exception: If the GraphQL request itself fails (network error, missing
            token, etc.) — callers are expected to handle this and fall back
            to an empty dict, matching the rest of the enrichment pipeline.
    """
    variables = {"owner": owner, "repo": repo, "number": number}

    result = execute_graphql_query(_PR_CONVERSATION_QUERY, variables)

    if "errors" in result:
        log(f"GraphQL errors fetching conversation for {owner}/{repo}#{number}: {result['errors']}",
            node="graphql", level="DEBUG")

    repository = (result.get("data") or {}).get("repository") or {}
    return repository.get("pullRequest") or {}


def _fetch_connection(
    query: str,
    variables: dict[str, Any],
    path: tuple[str, ...],
    max_pages: int,
) -> dict[str, Any]:
    """Walk a paginated GraphQL connection, aggregating nodes across pages.

    Returns {"nodes": [...], "totalCount": N}. totalCount is the connection's
    own total (the search connection reports it as issueCount), so callers
    can detect a short fetch. None means the query failed, letting callers
    fall back to another source without exception handling.
    """
    nodes: list[dict[str, Any]] = []
    total_count: int | None = None
    cursor = variables.get("cursor")
    for _page in range(max_pages):
        try:
            result = execute_graphql_query(query, {**variables, "cursor": cursor})
        except Exception as e:
            log(f"GraphQL query failed: {e}", node="graphql", level="ERROR")
            return {"nodes": [], "totalCount": None}
        if "errors" in result:
            log(f"GraphQL errors: {result['errors']}", node="graphql", level="ERROR")
            return {"nodes": [], "totalCount": None}

        data: Any = result.get("data") or {}
        for key in path:
            data = (data.get(key) or {}) if isinstance(data, dict) else {}
        if not data:
            return {"nodes": [], "totalCount": None}

        for total_key in ("totalCount", "issueCount"):
            if isinstance(data, dict) and total_key in data:
                total_count = data[total_key]
        nodes.extend(node for node in data.get("nodes") or [] if node)

        page_info = data.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            return {"nodes": nodes, "totalCount": total_count}
        cursor = page_info.get("endCursor")
        if not cursor:
            break
    return {"nodes": nodes, "totalCount": total_count}


def fetch_repository_issues(owner: str, repo: str, max_pages: int = 30) -> dict[str, Any]:
    """Fetch all issues in a repository with labels, author and assignees.

    Returns {"nodes": [issue node, ...], "totalCount": int} where totalCount
    is the repository's full issue count. On any query failure returns
    {"nodes": [], "totalCount": None} so callers can fall back to another
    source.
    """
    return _fetch_connection(
        _ISSUES_LISTING_QUERY,
        {"owner": owner, "repo": repo},
        ("repository", "issues"),
        max_pages,
    )


def fetch_repository_pull_requests(owner: str, repo: str, max_pages: int = 40) -> dict[str, Any]:
    """Fetch all pull requests in a repository with labels, draft state,
    merge state and changed file paths.

    Returns {"nodes": [pull request node, ...], "totalCount": int} where
    totalCount is the repository's full PR count. On any query failure
    returns {"nodes": [], "totalCount": None} so callers can fall back to
    another source.
    """
    return _fetch_connection(
        _PULL_REQUESTS_LISTING_QUERY,
        {"owner": owner, "repo": repo},
        ("repository", "pullRequests"),
        max_pages,
    )


def search_pull_requests(query: str, max_pages: int = 10) -> dict[str, Any]:
    """Search PRs via GraphQL, returning {"nodes": [...], "totalCount": int}.

    Unlike the MCP REST search, the nodes are full PullRequest objects with
    mergedAt, so merge state is real. The search index serves at most 1000
    results per query (10 pages of 100): a fetch that stops there while
    totalCount reports more is incomplete, not exhaustive.
    """
    return _fetch_connection(
        _PULL_REQUEST_SEARCH_QUERY,
        {"query": query},
        ("search",),
        max_pages,
    )


def _extract_field_value(field_node: dict[str, Any]) -> tuple[str | None, Any]:
    """Extract field name and value from a fieldValues node.

    Args:
        field_node: A node from fieldValues.nodes

    Returns:
        Tuple of (field_name, field_value) or (None, None) if cannot extract
    """
    typename = field_node.get("__typename", "")

    if typename == "ProjectV2ItemFieldSingleSelectValue":
        field_name = field_node.get("field", {}).get("name")
        value = field_node.get("name")
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldTextValue":
        field_name = field_node.get("field", {}).get("name")
        value = field_node.get("text")
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldDateValue":
        field_name = field_node.get("field", {}).get("name")
        value = field_node.get("date")
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldNumberValue":
        field_name = field_node.get("field", {}).get("name")
        value = field_node.get("number")
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldIterationValue":
        field_name = field_node.get("field", {}).get("name")
        value = {
            "title": field_node.get("title"),
            "startDate": field_node.get("startDate"),
            "duration": field_node.get("duration"),
        }
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldLabelValue":
        field_name = field_node.get("field", {}).get("name")
        labels_nodes = field_node.get("labels", {}).get("nodes", [])
        value = [l.get("name") for l in labels_nodes if l.get("name")]
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldMilestoneValue":
        field_name = field_node.get("field", {}).get("name")
        milestone = field_node.get("milestone", {})
        value = {
            "title": milestone.get("title"),
            "dueOn": milestone.get("dueOn"),
        }
        return (field_name, value)

    elif typename == "ProjectV2ItemFieldRepositoryValue":
        field_name = field_node.get("field", {}).get("name")
        repo = field_node.get("repository", {})
        value = repo.get("nameWithOwner")
        return (field_name, value)

    return (None, None)


def get_project_board_items(
    project_number: int,
    org_name: str = "kubevirt",
    filter_repo: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch all items from a GitHub Project V2 board with all field metadata.

    Args:
        project_number: GitHub Project V2 number (e.g., 19)
        org_name: GitHub organization name (default: "kubevirt")
        filter_repo: Optional repository to filter by (e.g., "kubevirt/enhancements")

    Returns:
        List of items, each with:
        - number: Issue/PR number
        - title: Issue/PR title
        - url: GitHub URL
        - state: Issue/PR state
        - content_type: "Issue" or "PullRequest"
        - repository: Repository name (e.g., "kubevirt/enhancements")
        - fields: Dict of field_name -> field_value for all project fields
    """
    log(f"Fetching project board #{project_number} from {org_name}", node="graphql")

    items = []
    variables = {
        "orgName": org_name,
        "projectNumber": project_number,
        "cursor": None,
    }
    has_next_page = True

    while has_next_page:
        try:
            result = execute_graphql_query(_PROJECT_BOARD_QUERY, variables)
        except Exception as e:
            log(f"GraphQL query failed: {e}", node="graphql", level="ERROR")
            return items

        if "errors" in result:
            log(f"GraphQL errors: {result['errors']}", node="graphql", level="ERROR")
            return items

        org = (result.get("data") or {}).get("organization") or {}
        project = org.get("projectV2") or {}
        data = project.get("items") or {}

        if not org.get("projectV2"):
            log(f"Project board #{project_number} not accessible — ensure the GitHub token "
                "has 'read:project' scope", node="graphql", level="WARNING")
            return items

        for item in data.get("nodes", []):
            content = item.get("content")
            if not content:
                continue

            content_type = content.get("__typename")
            if content_type not in ("Issue", "PullRequest"):
                continue

            repo = content.get("repository", {}).get("nameWithOwner", "")

            # Filter by repository if specified
            if filter_repo and repo != filter_repo:
                continue

            # Extract all field values
            fields = {}
            for field_node in item.get("fieldValues", {}).get("nodes", []):
                field_name, field_value = _extract_field_value(field_node)
                if field_name and field_value is not None:
                    fields[field_name] = field_value

            # Issue-level owner data and comments (absent on PullRequest
            # items, which the board listing does not consume).
            item_data = {
                "item_id": item.get("id"),
                "number": content.get("number"),
                "title": content.get("title"),
                "url": content.get("url"),
                "state": content.get("state"),
                "body": content.get("body"),
                "content_type": content_type,
                "repository": repo,
                "fields": fields,
            }
            if content_type == "Issue":
                item_data["author"] = (content.get("author") or {}).get("login")
                item_data["assignees"] = [
                    node.get("login") for node in
                    (content.get("assignees") or {}).get("nodes", []) if node.get("login")
                ]
                item_data["labels"] = [
                    node.get("name") for node in
                    (content.get("labels") or {}).get("nodes", []) if node.get("name")
                ]
                item_data["updated_at"] = content.get("updatedAt")
                # GraphQL last:N returns the newest N in chronological order.
                item_data["comments"] = [
                    {
                        "author": (node.get("author") or {}).get("login"),
                        "body": node.get("body") or "",
                        "created_at": node.get("createdAt"),
                    }
                    for node in (content.get("comments") or {}).get("nodes", [])
                ]

            items.append(item_data)

        page_info = data.get("pageInfo", {})
        has_next_page = page_info.get("hasNextPage", False)
        variables["cursor"] = page_info.get("endCursor")

    log(f"Fetched {len(items)} items from project board #{project_number}", node="graphql")
    return items


def get_veps_from_project_board(
    project_number: int,
    org_name: str = "kubevirt",
) -> dict[int, dict[str, Any]]:
    """Fetch VEPs from project board, returning a mapping by issue number.

    Filters to only include issues from kubevirt/enhancements repository.

    Args:
        project_number: GitHub Project V2 number
        org_name: GitHub organization name (default: "kubevirt")

    Returns:
        Dict mapping issue_number -> {title, url, state, fields: {...}}
    """
    items = get_project_board_items(
        project_number=project_number,
        org_name=org_name,
        filter_repo=ENHANCEMENTS_REPO,
    )

    veps = {}
    for item in items:
        if item.get("content_type") == "Issue":
            issue_number = item.get("number")
            if issue_number:
                vep = {
                    "item_id": item.get("item_id"),
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "state": item.get("state"),
                    "body": item.get("body"),
                    "fields": item.get("fields", {}),
                }
                for key in ("author", "assignees", "labels", "updated_at", "comments"):
                    if key in item:
                        vep[key] = item[key]
                veps[issue_number] = vep

    log(f"Found {len(veps)} VEPs on project board #{project_number}", node="graphql")
    return veps


def get_project_field_metadata(
    project_number: int,
    org_name: str = "kubevirt",
) -> dict[str, Any]:
    """Fetch project node ID and all field definitions from a Project V2 board.

    Results are cached per project_number for the lifetime of the process
    (field definitions don't change within a single run).

    Args:
        project_number: GitHub Project V2 number (e.g., 19)
        org_name: GitHub organization name (default: "kubevirt")

    Returns:
        Dict with:
        - project_id: The project node ID (e.g., "PVT_...")
        - fields: Dict mapping field_name -> {"id": "PVTF_...", "type": "TEXT", ...}
        Empty dict on error.
    """
    if project_number in _field_metadata_cache:
        return _field_metadata_cache[project_number]

    log(f"Fetching field metadata for project board #{project_number}", node="graphql")

    variables = {
        "orgName": org_name,
        "projectNumber": project_number,
    }

    try:
        result = execute_graphql_query(_PROJECT_FIELDS_QUERY, variables)
    except Exception as e:
        log(f"GraphQL field metadata query failed: {e}", node="graphql", level="ERROR")
        return {}

    if "errors" in result:
        log(f"GraphQL errors fetching field metadata: {result['errors']}", node="graphql", level="ERROR")
        return {}

    org = (result.get("data") or {}).get("organization") or {}
    project = org.get("projectV2") or {}

    if not project:
        log(f"Project board #{project_number} not accessible for field metadata", node="graphql", level="WARNING")
        return {}

    project_id = project.get("id")
    fields_data = project.get("fields", {}).get("nodes", [])

    fields = {}
    for field in fields_data:
        if not field:
            continue
        name = field.get("name")
        field_id = field.get("id")
        if name and field_id:
            field_info = {
                "id": field_id,
                "type": field.get("dataType", "UNKNOWN"),
            }
            # Include options for single-select fields
            if "options" in field:
                field_info["options"] = field["options"]
            fields[name] = field_info

    metadata = {
        "project_id": project_id,
        "fields": fields,
    }

    _field_metadata_cache[project_number] = metadata
    log(f"Cached field metadata for project #{project_number}: {len(fields)} fields (project_id={project_id})", node="graphql")
    return metadata


def update_project_item_field(
    project_id: str,
    item_id: str,
    field_id: str,
    value: dict[str, Any],
) -> bool:
    """Update a single field value on a project board item.

    Args:
        project_id: Project node ID (e.g., "PVT_...")
        item_id: Item node ID (e.g., "PVTI_...")
        field_id: Field node ID (e.g., "PVTF_...")
        value: Field value dict, e.g. {"text": "GREEN"} for text fields,
               {"singleSelectOptionId": "..."} for single-select fields

    Returns:
        True on success, False on error
    """
    variables = {
        "projectId": project_id,
        "itemId": item_id,
        "fieldId": field_id,
        "value": value,
    }

    try:
        result = execute_graphql_query(_UPDATE_FIELD_MUTATION, variables)
    except Exception as e:
        log(f"GraphQL mutation failed for field {field_id}: {e}", node="graphql", level="ERROR")
        return False

    if "errors" in result:
        log(f"GraphQL mutation errors for field {field_id}: {result['errors']}", node="graphql", level="ERROR")
        return False

    return True


def update_project_item_fields(
    project_id: str,
    item_id: str,
    field_updates: dict[str, str],
    field_metadata: dict[str, Any],
) -> int:
    """Update multiple fields on a project board item.

    Looks up field IDs from metadata and calls update_project_item_field()
    for each field. All target fields are expected to be TEXT type.

    Args:
        project_id: Project node ID (e.g., "PVT_...")
        item_id: Item node ID (e.g., "PVTI_...")
        field_updates: Dict mapping field_name -> text_value
                       e.g. {"Agent Urgency": "GREEN", "Agent Comment": "On track"}
        field_metadata: Field metadata from get_project_field_metadata(),
                        specifically the "fields" sub-dict

    Returns:
        Count of successfully updated fields
    """
    success_count = 0

    for field_name, text_value in field_updates.items():
        field_info = field_metadata.get(field_name)
        if not field_info:
            log(f"Field '{field_name}' not found in project metadata, skipping", node="graphql", level="WARNING")
            continue

        field_id = field_info["id"]
        value = {"text": text_value}

        if update_project_item_field(project_id, item_id, field_id, value):
            success_count += 1

    return success_count


def clear_project_item_field(
    project_id: str,
    item_id: str,
    field_id: str,
) -> bool:
    """Unset a single field value on a project board item.

    Uses clearProjectV2ItemFieldValue, which removes the field's stored
    value entirely (as opposed to updateProjectV2ItemFieldValue with an
    empty string, which stores an actual empty-string value).

    Args:
        project_id: Project node ID (e.g., "PVT_...")
        item_id: Item node ID (e.g., "PVTI_...")
        field_id: Field node ID (e.g., "PVTF_...")

    Returns:
        True on success, False on error
    """
    variables = {
        "projectId": project_id,
        "itemId": item_id,
        "fieldId": field_id,
    }

    try:
        result = execute_graphql_query(_CLEAR_FIELD_MUTATION, variables)
    except Exception as e:
        log(f"GraphQL clear mutation failed for field {field_id}: {e}", node="graphql", level="ERROR")
        return False

    if "errors" in result:
        log(f"GraphQL clear mutation errors for field {field_id}: {result['errors']}", node="graphql", level="ERROR")
        return False

    return True


def clear_project_item_fields(
    project_id: str,
    item_id: str,
    field_names: list[str],
    field_metadata: dict[str, Any],
) -> int:
    """Unset multiple fields on a project board item.

    Looks up field IDs from metadata and calls clear_project_item_field()
    for each field name. Used to reconcile agent-owned fields on board
    items that are no longer in scope (e.g. removed from milestone).

    Args:
        project_id: Project node ID (e.g., "PVT_...")
        item_id: Item node ID (e.g., "PVTI_...")
        field_names: List of field names to clear, e.g.
                     ["Agent Urgency", "Agent Comment"]
        field_metadata: Field metadata from get_project_field_metadata(),
                        specifically the "fields" sub-dict

    Returns:
        Count of successfully cleared fields
    """
    success_count = 0

    for field_name in field_names:
        field_info = field_metadata.get(field_name)
        if not field_info:
            log(f"Field '{field_name}' not found in project metadata, skipping", node="graphql", level="WARNING")
            continue

        field_id = field_info["id"]

        if clear_project_item_field(project_id, item_id, field_id):
            success_count += 1

    return success_count
