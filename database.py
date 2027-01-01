"""Simple SQLite helpers for Insights.

This module abstracts the small SQLite database used by both the CLI and the
web interface. Each function wraps a query so callers don't need to know SQL.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from typing import Dict, Iterable, Optional, List
from datetime import datetime, timedelta

DB_PATH = "insights.db"


def init_db(db_path: str = DB_PATH) -> None:
    """Create tables if the database file is empty."""
    with sqlite3.connect(db_path) as conn:
        # Table storing RSS feeds that users have added
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feeds (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE,
                title TEXT,
                feed_type TEXT,
                last_post TEXT,
                item_count INTEGER,
                last_checked TEXT
            )
            """
        )
        # Upgrade existing feeds table with new columns
        cur = conn.execute("PRAGMA table_info(feeds)")
        columns = [row[1] for row in cur.fetchall()]
        if "feed_type" not in columns:
            conn.execute("ALTER TABLE feeds ADD COLUMN feed_type TEXT")
        if "last_post" not in columns:
            conn.execute("ALTER TABLE feeds ADD COLUMN last_post TEXT")
        if "item_count" not in columns:
            conn.execute("ALTER TABLE feeds ADD COLUMN item_count INTEGER")
        if "last_checked" not in columns:
            conn.execute("ALTER TABLE feeds ADD COLUMN last_checked TEXT")
        # Each processed episode is stored here along with its state
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feed_id INTEGER,
                url TEXT UNIQUE,
                title TEXT,
                transcript TEXT,
                summary TEXT,
                action_items TEXT,
                status TEXT,
                published TEXT,
                processed_at TEXT,
                FOREIGN KEY(feed_id) REFERENCES feeds(id)
            )
            """
        )
        # Created JIRA tickets are tracked in a separate table
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jira_tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                action_item TEXT,
                ticket_key TEXT,
                ticket_url TEXT,
                FOREIGN KEY(episode_id) REFERENCES episodes(id)
            )
            """
        )
        # Generated articles are stored here
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER,
                topic TEXT,
                style TEXT,
                content TEXT,
                created_at TEXT,
                FOREIGN KEY(episode_id) REFERENCES episodes(id)
            )
            """
        )
        # Social media posts generated for articles
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS social_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                article_id INTEGER,
                platform TEXT,
                content TEXT,
                image_url TEXT,
                created_at TEXT,
                used INTEGER DEFAULT 0,
                FOREIGN KEY(article_id) REFERENCES articles(id)
            )
            """
        )
        # Upgrade social_posts table to include image_url if missing
        cur = conn.execute("PRAGMA table_info(social_posts)")
        social_columns = [row[1] for row in cur.fetchall()]
        if "image_url" not in social_columns:
            conn.execute("ALTER TABLE social_posts ADD COLUMN image_url TEXT")
        # LinkedIn OAuth tokens storage
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS linkedin_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                access_token TEXT,
                refresh_token TEXT,
                expires_at TEXT,
                member_id TEXT,
                user_urn TEXT,
                display_name TEXT,
                email TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # Threads OAuth tokens storage
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS threads_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                access_token TEXT,
                expires_at TEXT,
                user_id TEXT,
                username TEXT,
                display_name TEXT,
                profile_picture_url TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # Facebook OAuth tokens storage (Pages + Groups)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS facebook_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                access_token TEXT,
                expires_at TEXT,
                user_id TEXT,
                user_name TEXT,
                page_id TEXT,
                page_name TEXT,
                page_access_token TEXT,
                group_ids TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # X/Twitter OAuth tokens storage
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS twitter_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                access_token TEXT,
                refresh_token TEXT,
                expires_at TEXT,
                user_id TEXT,
                username TEXT,
                display_name TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # Instagram OAuth tokens storage (Instagram Login flavor)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS instagram_tokens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                access_token TEXT,
                expires_at TEXT,
                user_id TEXT,
                ig_user_id TEXT,
                username TEXT,
                display_name TEXT,
                profile_picture_url TEXT,
                account_type TEXT,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # Scheduled posts queue for LinkedIn and other platforms
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scheduled_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                social_post_id INTEGER,
                article_id INTEGER,
                standalone_post_id INTEGER,
                post_type TEXT,
                platform TEXT DEFAULT 'linkedin',
                scheduled_for TEXT,
                status TEXT DEFAULT 'pending',
                linkedin_post_urn TEXT,
                error_message TEXT,
                created_at TEXT,
                posted_at TEXT,
                retry_count INTEGER DEFAULT 0,
                FOREIGN KEY(social_post_id) REFERENCES social_posts(id),
                FOREIGN KEY(article_id) REFERENCES articles(id),
                FOREIGN KEY(standalone_post_id) REFERENCES standalone_posts(id)
            )
            """
        )
        # Upgrade scheduled_posts table to include missing columns
        cur = conn.execute("PRAGMA table_info(scheduled_posts)")
        sched_columns = [row[1] for row in cur.fetchall()]
        if "standalone_post_id" not in sched_columns:
            conn.execute("ALTER TABLE scheduled_posts ADD COLUMN standalone_post_id INTEGER")
        if "retry_count" not in sched_columns:
            conn.execute("ALTER TABLE scheduled_posts ADD COLUMN retry_count INTEGER DEFAULT 0")
        # Schedule settings for configurable time slots
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schedule_settings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                setting_key TEXT UNIQUE,
                setting_value TEXT,
                updated_at TEXT
            )
            """
        )
        # Time slots for queue-based scheduling
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schedule_time_slots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                day_of_week INTEGER,
                time_slot TEXT,
                enabled INTEGER DEFAULT 1,
                created_at TEXT
            )
            """
        )
        # Platform assignments for time slots (many-to-many)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS time_slot_platforms (
                slot_id INTEGER NOT NULL,
                platform TEXT NOT NULL,
                PRIMARY KEY (slot_id, platform),
                FOREIGN KEY(slot_id) REFERENCES schedule_time_slots(id) ON DELETE CASCADE
            )
            """
        )
        # Platform daily posting limits
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS platform_daily_limits (
                platform TEXT PRIMARY KEY,
                max_posts_per_day INTEGER DEFAULT 0
            )
            """
        )
        # Standalone posts for the Command Center (not tied to articles)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS standalone_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_type TEXT,
                source_content TEXT,
                platform TEXT,
                content TEXT,
                image_url TEXT,
                created_at TEXT,
                used INTEGER DEFAULT 0,
                repost INTEGER DEFAULT 0
            )
            """
        )
        # Upgrade standalone_posts table to include newer columns if missing
        cur = conn.execute("PRAGMA table_info(standalone_posts)")
        standalone_columns = [row[1] for row in cur.fetchall()]
        if "image_url" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN image_url TEXT")
        if "repost" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN repost INTEGER DEFAULT 0")
        # Instagram media format: NULL/'feed' (single image) | 'carousel' | 'reel' | 'story'.
        # media_items is a JSON list of {"url": ..., "kind": "image"|"video"} for the
        # non-feed formats; feed keeps using the single image_url column.
        if "ig_post_type" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN ig_post_type TEXT")
        if "media_items" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN media_items TEXT")
        # ig_user_tags is a JSON list of {"username", "x", "y"} people-tags used
        # when publishing Instagram feed photos (the API supports tags there only).
        if "ig_user_tags" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN ig_user_tags TEXT")
        # video_url is the post's one video, for every platform (Instagram sends
        # it as a Reel). It is card-wide like image_url: the rows of a card share it.
        if "video_url" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN video_url TEXT")
        # ig_reel_options is a JSON object for an Instagram Reel's cover frame:
        # {"thumb_offset_ms": int}. The cover frame cannot be changed once a Reel is
        # published, so it is stored on the post and sent with it, whenever the queue
        # publishes it. (It used to hold the Reel's collaborators too; see below.)
        if "ig_reel_options" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN ig_reel_options TEXT")
        # Instagram people on a post, both JSON lists of lowercase usernames.
        # ig_collaborators are invited as collaborators (feed image, carousel and
        # Reel; each must accept before they show on the post). ig_reel_tags are
        # the accounts tagged when the post goes out as a Reel, where a tag is a
        # username only. Kept apart from ig_user_tags, whose entries carry x/y
        # positions on a photo and mean nothing on a video.
        if "ig_collaborators" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN ig_collaborators TEXT")
        if "ig_reel_tags" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN ig_reel_tags TEXT")
        # Where a LinkedIn, Threads or X post carries its link. link_comment is NULL
        # (follow the account's setting), 1 (the link leaves the post and goes out as
        # its first comment on LinkedIn, its first reply on Threads and X) or 0 (the
        # link stays in the post). Those platforms show posts that link out to fewer
        # people, so the comment is how a link gets there without that cost.
        # link_comment_state is a JSON note on what became of that comment, kept so a
        # comment the platform refused can be retried on the post that is already live.
        if "link_comment" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN link_comment INTEGER")
        if "link_comment_state" not in standalone_columns:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN link_comment_state TEXT")
        # A Reel's collaborators were first kept inside ig_reel_options. They now share
        # ig_collaborators with every other format, so one list is what Compose shows
        # and what publishes. Move any still in the old place; a row is touched only
        # while it holds them there, so running this again changes nothing.
        for row_id, raw_options, current in conn.execute(
            "SELECT id, ig_reel_options, ig_collaborators FROM standalone_posts "
            "WHERE ig_reel_options LIKE '%collaborators%'"
        ).fetchall():
            try:
                options = json.loads(raw_options)
            except (TypeError, ValueError):
                continue
            if not isinstance(options, dict) or "collaborators" not in options:
                continue
            moved = options.pop("collaborators")
            names = list(dict.fromkeys(
                str(name).strip().lstrip("@").lower()
                for name in (moved if isinstance(moved, list) else []) if str(name).strip()
            ))
            conn.execute(
                "UPDATE standalone_posts SET ig_collaborators = ?, ig_reel_options = ? WHERE id = ?",
                (current or (json.dumps(names) if names else None),
                 json.dumps(options) if options else None, row_id),
            )
        # URL sources - stores extracted content from URLs for reuse
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS url_sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT UNIQUE,
                title TEXT,
                description TEXT,
                content TEXT,
                og_image TEXT,
                created_at TEXT,
                last_used_at TEXT
            )
            """
        )
        # Uploaded images library - tracks images uploaded to Cloudinary or locally
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS uploaded_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT,
                url TEXT UNIQUE,
                storage TEXT,
                size INTEGER,
                created_at TEXT,
                media_type TEXT DEFAULT 'image'
            )
            """
        )
        # Upgrade uploaded_images to track media type (image vs video) if missing
        cur = conn.execute("PRAGMA table_info(uploaded_images)")
        uploaded_images_columns = [row[1] for row in cur.fetchall()]
        if "media_type" not in uploaded_images_columns:
            conn.execute("ALTER TABLE uploaded_images ADD COLUMN media_type TEXT DEFAULT 'image'")
        # Prompt library - curated, named prompts the user can reuse anywhere
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prompt_library (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        # Generated YouTube thumbnails
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generated_thumbnails (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                youtube_url TEXT,
                video_id TEXT,
                title TEXT,
                channel TEXT,
                aspect TEXT,
                style TEXT,
                prompt TEXT,
                image_relpath TEXT,
                created_at TEXT
            )
            """
        )
        # Application users for login authentication
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login_at TIMESTAMP
            )
            """
        )
        # Audit log of mutating actions and named auth events
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                user_id INTEGER,
                username TEXT,
                action TEXT NOT NULL,
                method TEXT,
                path TEXT,
                endpoint TEXT,
                target TEXT,
                status_code INTEGER,
                ip TEXT,
                user_agent TEXT,
                duration_ms INTEGER,
                details TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_activity_log_ts ON activity_log(ts DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_activity_log_user ON activity_log(user_id, ts DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_activity_log_action ON activity_log(action, ts DESC)"
        )
        # AI usage metering: one row per paid (or local) generation call, with
        # tokens + estimated cost and whether it ran proactively or reactively.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS usage_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                mode TEXT NOT NULL,
                category TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                audio_seconds REAL NOT NULL DEFAULT 0,
                images INTEGER NOT NULL DEFAULT 0,
                cost_usd REAL NOT NULL DEFAULT 0,
                user_id INTEGER,
                username TEXT,
                details TEXT,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_events_ts ON usage_events(ts DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_events_mode ON usage_events(mode, ts DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_usage_events_category ON usage_events(category, ts DESC)"
        )
        # Content briefs: reusable "content requests" the agent runs to procure
        # source material and prepare draft posts/articles for review.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS content_briefs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                instructions TEXT NOT NULL,
                content_type TEXT NOT NULL DEFAULT 'posts',
                platforms TEXT,
                tone TEXT DEFAULT 'professional',
                posts_per_platform INTEGER DEFAULT 3,
                article_count INTEGER DEFAULT 0,
                article_style TEXT DEFAULT 'blog',
                focus_sources TEXT,
                must_include_keywords TEXT,
                audience_persona TEXT,
                use_web_search INTEGER DEFAULT 1,
                use_saved_sources INTEGER DEFAULT 1,
                cadence TEXT NOT NULL DEFAULT 'manual',
                run_time TEXT,
                run_days TEXT,
                next_run_at TEXT,
                enabled INTEGER DEFAULT 1,
                auto_queue INTEGER DEFAULT 0,
                review_window_hours INTEGER DEFAULT 24,
                max_sources_per_run INTEGER DEFAULT 5,
                max_cost_usd REAL DEFAULT 0.5,
                max_drafts_per_run INTEGER DEFAULT 30,
                last_run_at TEXT,
                last_run_status TEXT,
                created_at TEXT,
                updated_at TEXT,
                user_id INTEGER,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
            )
            """
        )
        # Per-run history / live status for content brief executions.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS content_brief_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                brief_id INTEGER NOT NULL,
                trigger TEXT NOT NULL DEFAULT 'manual',
                status TEXT NOT NULL DEFAULT 'running',
                started_at TEXT,
                finished_at TEXT,
                sources_found INTEGER DEFAULT 0,
                sources_used INTEGER DEFAULT 0,
                posts_created INTEGER DEFAULT 0,
                articles_created INTEGER DEFAULT 0,
                cost_usd REAL DEFAULT 0,
                error_message TEXT,
                log TEXT,
                FOREIGN KEY(brief_id) REFERENCES content_briefs(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_brief_runs_brief ON content_brief_runs(brief_id, started_at DESC)"
        )
        # Link agent-generated drafts back to the brief/run that produced them.
        cur = conn.execute("PRAGMA table_info(standalone_posts)")
        sp_cols = [row[1] for row in cur.fetchall()]
        if "brief_id" not in sp_cols:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN brief_id INTEGER")
        if "brief_run_id" not in sp_cols:
            conn.execute("ALTER TABLE standalone_posts ADD COLUMN brief_run_id INTEGER")
        cur = conn.execute("PRAGMA table_info(articles)")
        art_cols = [row[1] for row in cur.fetchall()]
        if "brief_id" not in art_cols:
            conn.execute("ALTER TABLE articles ADD COLUMN brief_id INTEGER")
        if "brief_run_id" not in art_cols:
            conn.execute("ALTER TABLE articles ADD COLUMN brief_run_id INTEGER")
        if "source_type" not in art_cols:
            conn.execute("ALTER TABLE articles ADD COLUMN source_type TEXT")
        # ── Content Library ────────────────────────────────────────────────
        # Catalogue of an on-disk media archive, sorted by year and category.
        # A "root" is a folder the user has registered: either a source archive
        # to classify, or a hand-sorted folder whose subfolder names supply the
        # taxonomy.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_roots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                path TEXT NOT NULL UNIQUE,
                label TEXT,
                role TEXT NOT NULL DEFAULT 'source',
                created_at TEXT
            )
            """
        )
        # One scan run. Holds the aggregate counters shown on the dashboard and
        # the JSON stats blob from the classifier so a finished run stays fully
        # inspectable without recomputing anything.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                root_id INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'scanning',
                phase TEXT,
                files_total INTEGER DEFAULT 0,
                events_total INTEGER DEFAULT 0,
                events_done INTEGER DEFAULT 0,
                bytes_downloaded INTEGER DEFAULT 0,
                stats TEXT,
                started_at TEXT,
                finished_at TEXT,
                error_message TEXT,
                FOREIGN KEY(root_id) REFERENCES library_roots(id) ON DELETE CASCADE
            )
            """
        )
        # One row per catalogued file. Deliberately denormalised: the whole
        # point of the catalogue is to answer "show me 2019 MMA video" without
        # touching the filesystem, and the archives involved are large enough
        # that a join per row would be felt.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL,
                path TEXT NOT NULL,
                rel_path TEXT,
                name TEXT,
                ext TEXT,
                kind TEXT,
                size INTEGER DEFAULT 0,
                mtime REAL,
                materialized INTEGER DEFAULT 0,
                captured_at TEXT,
                date_source TEXT,
                year INTEGER,
                month INTEGER,
                event_key TEXT,
                dup_group INTEGER DEFAULT 1,
                category TEXT,
                subcategory TEXT,
                confidence REAL DEFAULT 0,
                classified_by TEXT,
                caption TEXT,
                notes TEXT,
                FOREIGN KEY(scan_id) REFERENCES library_scans(id) ON DELETE CASCADE
            )
            """
        )
        for stmt in (
            "CREATE INDEX IF NOT EXISTS idx_lib_files_scan ON library_files(scan_id)",
            "CREATE INDEX IF NOT EXISTS idx_lib_files_cat ON library_files(scan_id, category)",
            "CREATE INDEX IF NOT EXISTS idx_lib_files_year ON library_files(scan_id, year)",
            "CREATE INDEX IF NOT EXISTS idx_lib_files_event ON library_files(scan_id, event_key)",
            "CREATE INDEX IF NOT EXISTS idx_lib_files_dup ON library_files(scan_id, dup_group)",
            # A file appears once per scan. This is what lets a rescan add only
            # what is new instead of duplicating the whole catalogue.
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_lib_files_path ON library_files(scan_id, path)",
        ):
            conn.execute(stmt)
        # Events are the unit the classifier actually labels; files inherit.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL,
                event_key TEXT NOT NULL,
                directory TEXT,
                file_count INTEGER DEFAULT 0,
                total_bytes INTEGER DEFAULT 0,
                year INTEGER,
                date_start TEXT,
                date_end TEXT,
                category TEXT,
                confidence REAL DEFAULT 0,
                classified_by TEXT,
                reason TEXT,
                captions TEXT,
                transcript TEXT,
                FOREIGN KEY(scan_id) REFERENCES library_scans(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_lib_events_key ON library_events(scan_id, event_key)"
        )
        # The taxonomy, learned from a triaged folder but editable afterwards.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                subcategories TEXT,
                keywords TEXT,
                example_count INTEGER DEFAULT 0,
                source TEXT DEFAULT 'learned',
                active INTEGER DEFAULT 1,
                created_at TEXT
            )
            """
        )
        # Proposed copy operations awaiting approval. Kept separate from
        # library_files so a plan can be rebuilt, re-approved, or discarded
        # without disturbing the catalogue it was derived from.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS library_plan_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL,
                file_id INTEGER NOT NULL,
                dest_rel TEXT NOT NULL,
                size INTEGER DEFAULT 0,
                category TEXT,
                year INTEGER,
                confidence REAL DEFAULT 0,
                collision INTEGER DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'proposed',
                applied_at TEXT,
                error_message TEXT,
                FOREIGN KEY(scan_id) REFERENCES library_scans(id) ON DELETE CASCADE,
                FOREIGN KEY(file_id) REFERENCES library_files(id) ON DELETE CASCADE
            )
            """
        )
        for stmt in (
            "CREATE INDEX IF NOT EXISTS idx_lib_plan_scan ON library_plan_items(scan_id, state)",
            "CREATE INDEX IF NOT EXISTS idx_lib_plan_file ON library_plan_items(file_id)",
        ):
            conn.execute(stmt)

        # Keep the label a file carried before a taxonomy merge, so a
        # consolidation can be undone exactly rather than re-derived by paying
        # for classification again.
        cur = conn.execute("PRAGMA table_info(library_files)")
        lib_cols = [row[1] for row in cur.fetchall()]
        if lib_cols and "previous_category" not in lib_cols:
            conn.execute("ALTER TABLE library_files ADD COLUMN previous_category TEXT")
        # A label the owner set by hand. Classification is allowed to revise its
        # own guesses on a later pass; it is never allowed to revise a human
        # correction, or reviewing the archive would be endless.
        if lib_cols and "pinned" not in lib_cols:
            conn.execute("ALTER TABLE library_files ADD COLUMN pinned INTEGER DEFAULT 0")

        # Upgrade any existing DB with newer columns
        cur = conn.execute("PRAGMA table_info(episodes)")
        columns = [row[1] for row in cur.fetchall()]
        if "status" not in columns:
            conn.execute("ALTER TABLE episodes ADD COLUMN status TEXT")
            conn.execute("UPDATE episodes SET status = 'complete'")
        if "published" not in columns:
            conn.execute("ALTER TABLE episodes ADD COLUMN published TEXT")
        if "processed_at" not in columns:
            conn.execute("ALTER TABLE episodes ADD COLUMN processed_at TEXT")
        if "channel" not in columns:
            conn.execute("ALTER TABLE episodes ADD COLUMN channel TEXT")
        # ------------------------------------------------------------------
        # Connected social accounts
        #
        # Every platform used to hold exactly one login: each *_tokens table was
        # read with "LIMIT 1" and written with an upsert, so connecting a second
        # LinkedIn overwrote the first. social_accounts is the identity those
        # token rows now hang off, one row per (platform, external_id), which is
        # what lets a platform carry several logins at once.
        #
        # Everything that publishes keys on an account id rather than a bare
        # platform name: a saved post, a queue entry and a token all name the
        # account they belong to. account_id is left nullable throughout so rows
        # written before this existed still resolve: a NULL means "whichever
        # account is that platform's default", decided at publish time.
        # ------------------------------------------------------------------
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS social_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                platform TEXT NOT NULL,
                external_id TEXT,
                label TEXT,
                handle TEXT,
                display_name TEXT,
                avatar_url TEXT,
                is_default INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active',
                created_at TEXT,
                updated_at TEXT
            )
            """
        )
        for stmt in (
            # One row per login. external_id is the platform's own id for the
            # account, so re-running OAuth for an account already connected
            # updates it instead of adding a duplicate.
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_social_accounts_identity "
            "ON social_accounts(platform, external_id)",
            "CREATE INDEX IF NOT EXISTS idx_social_accounts_platform "
            "ON social_accounts(platform, is_default DESC, id)",
        ):
            conn.execute(stmt)

        _init_youtube_tables(conn)
        # Link every token table to the account it authenticates, and give the
        # post/queue tables the target account they publish as.
        for table, column in (
            ("linkedin_tokens", "account_id"),
            ("threads_tokens", "account_id"),
            ("facebook_tokens", "account_id"),
            ("twitter_tokens", "account_id"),
            ("instagram_tokens", "account_id"),
            ("youtube_tokens", "account_id"),
            ("standalone_posts", "account_id"),
            ("social_posts", "account_id"),
            ("scheduled_posts", "account_id"),
        ):
            cur = conn.execute(f"PRAGMA table_info({table})")
            cols = [row[1] for row in cur.fetchall()]
            if cols and column not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} INTEGER")

        # An account's standing choice about links: 1 sends the link of every
        # post it publishes as the post's first comment (LinkedIn) or first reply
        # (Threads, X). A post can still override it either way
        # (standalone_posts.link_comment).
        cur = conn.execute("PRAGMA table_info(social_accounts)")
        account_columns = [row[1] for row in cur.fetchall()]
        if "link_in_comment" not in account_columns:
            conn.execute(
                "ALTER TABLE social_accounts ADD COLUMN link_in_comment INTEGER DEFAULT 0"
            )
        # link_reply_blocked is a JSON note {error, at} set when the platform refused
        # an account's link comment for want of a permission. While it is set the
        # account's links stay in the post, so a scheduled post never goes out with
        # its link nowhere. Reconnecting the account, a comment that posts, or saving
        # the account's setting clears it.
        if "link_reply_blocked" not in account_columns:
            conn.execute("ALTER TABLE social_accounts ADD COLUMN link_reply_blocked TEXT")

        # A token table may only ever hold one row per account, or "which token
        # is this account's" stops having an answer. The partial index leaves
        # not-yet-migrated NULL rows alone.
        for table in ("linkedin_tokens", "threads_tokens", "facebook_tokens",
                      "twitter_tokens", "instagram_tokens", "youtube_tokens"):
            conn.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{table}_account "
                f"ON {table}(account_id) WHERE account_id IS NOT NULL"
            )

        _migrate_tokens_to_accounts(conn)
        _init_outreach_tables(conn)
        _init_inbox_tables(conn)
        _init_brand_tables(conn)
        _init_results_tables(conn)
        _init_plan_tables(conn)
        _init_video_tables(conn)
        _init_assistant_tables(conn)
        _init_handoff_table(conn)
        _init_graphics_columns(conn)
        conn.commit()


# Identity of a connected login, per platform: which token column holds the
# platform's own id for the account, and which ones describe it to a human.
# _TOKEN_IDENTITY drives both the one-time migration below and the account
# record written on every OAuth callback, so a migrated account and a freshly
# connected one are indistinguishable.
_TOKEN_IDENTITY = {
    "linkedin": {
        "table": "linkedin_tokens",
        "external_id": "member_id",
        "handle": "email",
        "display_name": "display_name",
        "avatar_url": None,
    },
    "threads": {
        "table": "threads_tokens",
        "external_id": "user_id",
        "handle": "username",
        "display_name": "display_name",
        "avatar_url": "profile_picture_url",
    },
    "twitter": {
        "table": "twitter_tokens",
        "external_id": "user_id",
        "handle": "username",
        "display_name": "display_name",
        "avatar_url": None,
    },
    "facebook": {
        # A Facebook login publishes as a Page, so the Page is the account.
        "table": "facebook_tokens",
        "external_id": "page_id",
        "handle": "page_name",
        "display_name": "page_name",
        "avatar_url": None,
    },
    "instagram": {
        "table": "instagram_tokens",
        "external_id": "ig_user_id",
        "handle": "username",
        "display_name": "display_name",
        "avatar_url": "profile_picture_url",
    },
    "youtube": {
        # One Google login can hold several channels; the channel is the account.
        "table": "youtube_tokens",
        "external_id": "channel_id",
        "handle": "handle",
        "display_name": "title",
        "avatar_url": "thumbnail_url",
    },
}

SOCIAL_PLATFORMS = ("linkedin", "threads", "twitter", "facebook", "instagram", "youtube")


def _migrate_tokens_to_accounts(conn: sqlite3.Connection) -> int:
    """Promote pre-multi-account token rows into social_accounts rows.

    Runs inside init_db on every start and is a no-op once every token row
    carries an account_id. An existing install therefore keeps publishing to
    exactly the login it was already connected to: that login simply becomes
    the platform's default account, which is what a NULL account_id on an old
    post or queue row resolves to.
    """
    now = datetime.utcnow().isoformat(timespec="seconds")
    migrated = 0
    for platform, ident in _TOKEN_IDENTITY.items():
        table = ident["table"]
        cur = conn.execute(f"PRAGMA table_info({table})")
        cols = [row[1] for row in cur.fetchall()]
        if not cols or "account_id" not in cols:
            continue
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM {table} WHERE account_id IS NULL ORDER BY id"
        ).fetchall()
        for row in rows:
            keys = row.keys()

            def field(name):
                return (row[name] if name and name in keys else None) or None

            external_id = field(ident["external_id"])
            if not external_id:
                # A half-finished connection (LinkedIn hands back no member id
                # until it is configured by hand). Key it on the token row so it
                # still becomes a real account, and the configure screen fills
                # the identity in later.
                external_id = f"pending:{table}:{row['id']}"
            account_id = _upsert_account_row(
                conn,
                platform=platform,
                external_id=str(external_id),
                display_name=field(ident["display_name"]),
                handle=field(ident["handle"]),
                avatar_url=field(ident["avatar_url"]),
                now=now,
            )
            conn.execute(
                f"UPDATE {table} SET account_id = ? WHERE id = ?",
                (account_id, row["id"]),
            )
            migrated += 1

        # Old posts and queue entries name only a platform. Point them at that
        # platform's default account so the row keeps publishing where it did.
        default_id = _default_account_id(conn, platform)
        if default_id:
            for tbl in ("standalone_posts", "social_posts", "scheduled_posts"):
                cur = conn.execute(f"PRAGMA table_info({tbl})")
                if "account_id" not in [c[1] for c in cur.fetchall()]:
                    continue
                conn.execute(
                    f"UPDATE {tbl} SET account_id = ? "
                    f"WHERE account_id IS NULL AND platform = ?",
                    (default_id, platform),
                )
    return migrated


def _default_account_id(conn: sqlite3.Connection, platform: str):
    """The account new work for ``platform`` goes to, or None if none exist."""
    cur = conn.execute(
        "SELECT id FROM social_accounts WHERE platform = ? AND status != 'removed' "
        "ORDER BY is_default DESC, id LIMIT 1",
        (platform,),
    )
    row = cur.fetchone()
    return row[0] if row else None


def _upsert_account_row(
    conn: sqlite3.Connection,
    platform: str,
    external_id: str,
    display_name=None,
    handle=None,
    avatar_url=None,
    label=None,
    now=None,
) -> int:
    """Insert or refresh one account, returning its id.

    The first account a platform gets becomes its default; later ones do not
    steal that, so connecting a second login never silently redirects posts
    that were already going to the first.
    """
    now = now or datetime.utcnow().isoformat(timespec="seconds")
    cur = conn.execute(
        "SELECT id FROM social_accounts WHERE platform = ? AND external_id = ?",
        (platform, external_id),
    )
    existing = cur.fetchone()
    if existing:
        account_id = existing[0]
        # Only overwrite profile fields we were actually given: a callback that
        # skipped the profile endpoint must not blank out a known name.
        sets, params = ["updated_at = ?", "status = 'active'"], [now]
        # A reconnect may carry the permission a link comment was refused for,
        # so the next post tries the comment again.
        if "link_reply_blocked" in [c[1] for c in conn.execute("PRAGMA table_info(social_accounts)")]:
            sets.append("link_reply_blocked = NULL")
        for column, value in (
            ("display_name", display_name),
            ("handle", handle),
            ("avatar_url", avatar_url),
            ("label", label),
        ):
            if value:
                sets.insert(0, f"{column} = ?")
                params.insert(0, value)
        params.append(account_id)
        conn.execute(
            f"UPDATE social_accounts SET {', '.join(sets)} WHERE id = ?", params
        )
        return account_id

    holder = _default_account_id(conn, platform)
    if holder is None:
        is_default = 1
    else:
        holder_id = conn.execute(
            "SELECT external_id FROM social_accounts WHERE id = ?", (holder,)
        ).fetchone()[0]
        # A placeholder cannot publish anything, so it must not hold the default
        # against an account that can. Without this, connecting a real account
        # after an unidentified one would leave bare-platform posts aimed at the
        # one account that is guaranteed to fail.
        is_default = 1 if (
            str(holder_id or "").startswith("pending:")
            and not external_id.startswith("pending:")
        ) else 0
        if is_default:
            conn.execute(
                "UPDATE social_accounts SET is_default = 0 WHERE platform = ?",
                (platform,),
            )
    cur = conn.execute(
        """
        INSERT INTO social_accounts
            (platform, external_id, label, handle, display_name, avatar_url,
             is_default, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
        """,
        (platform, external_id, label, handle, display_name, avatar_url,
         is_default, now, now),
    )
    return cur.lastrowid


def get_feed(url: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve a feed record by its RSS URL."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM feeds WHERE url = ?", (url,))
        return cur.fetchone()


def get_feed_by_id(feed_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Return a feed row given its integer ``id``."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM feeds WHERE id = ?", (feed_id,))
        return cur.fetchone()


def list_feeds(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return all stored feeds ordered by title."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM feeds ORDER BY title")
        return cur.fetchall()


def delete_feed(feed_id: int, db_path: str = DB_PATH) -> None:
    """Delete a feed and all associated episodes, articles, and tickets."""
    with sqlite3.connect(db_path) as conn:
        # Delete tickets for episodes in this feed
        conn.execute(
            """
            DELETE FROM jira_tickets WHERE episode_id IN (
                SELECT id FROM episodes WHERE feed_id = ?
            )
            """,
            (feed_id,),
        )
        # Delete articles for episodes in this feed
        conn.execute(
            """
            DELETE FROM articles WHERE episode_id IN (
                SELECT id FROM episodes WHERE feed_id = ?
            )
            """,
            (feed_id,),
        )
        # Delete episodes for this feed
        conn.execute("DELETE FROM episodes WHERE feed_id = ?", (feed_id,))
        # Delete the feed itself
        conn.execute("DELETE FROM feeds WHERE id = ?", (feed_id,))
        conn.commit()


def delete_feeds_bulk(feed_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple feeds and all their associated data. Returns count deleted."""
    if not feed_ids:
        return 0
    placeholders = ",".join("?" * len(feed_ids))
    with sqlite3.connect(db_path) as conn:
        # Delete tickets for episodes in these feeds
        conn.execute(
            f"""
            DELETE FROM jira_tickets WHERE episode_id IN (
                SELECT id FROM episodes WHERE feed_id IN ({placeholders})
            )
            """,
            feed_ids,
        )
        # Delete articles for episodes in these feeds
        conn.execute(
            f"""
            DELETE FROM articles WHERE episode_id IN (
                SELECT id FROM episodes WHERE feed_id IN ({placeholders})
            )
            """,
            feed_ids,
        )
        # Delete episodes for these feeds
        conn.execute(
            f"DELETE FROM episodes WHERE feed_id IN ({placeholders})",
            feed_ids,
        )
        # Delete the feeds themselves
        cur = conn.execute(
            f"DELETE FROM feeds WHERE id IN ({placeholders})",
            feed_ids,
        )
        conn.commit()
        return cur.rowcount


def add_feed(url: str, title: str, db_path: str = DB_PATH) -> int:
    """Insert a new feed if needed and return its ``id``."""
    with sqlite3.connect(db_path) as conn:
        # ``INSERT OR IGNORE`` lets us call this repeatedly with the same URL
        cur = conn.execute(
            "INSERT OR IGNORE INTO feeds (url, title) VALUES (?, ?)",
            (url, title),
        )
        # ``rowcount`` will be >0 when a new row was inserted
        if cur.rowcount:
            feed_id = cur.lastrowid
        else:
            cur = conn.execute("SELECT id FROM feeds WHERE url = ?", (url,))
            feed_id = cur.fetchone()[0]
        conn.commit()
        return feed_id


def update_feed_metadata(
    feed_id: int,
    feed_type: str,
    last_post: str | None,
    item_count: int,
    db_path: str = DB_PATH,
) -> None:
    """Update cached metadata for a feed."""
    from datetime import datetime
    last_checked = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE feeds 
            SET feed_type = ?, last_post = ?, item_count = ?, last_checked = ?
            WHERE id = ?
            """,
            (feed_type, last_post, item_count, last_checked, feed_id),
        )
        conn.commit()


def get_episode(url: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve a processed episode by its audio URL."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM episodes WHERE url = ?", (url,))
        return cur.fetchone()


def save_episode(
    url: str,
    title: str,
    transcript: str,
    summary: str,
    action_items: Iterable[str],
    feed_id: int,
    published: str | None = None,
    channel: str | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Persist a fully processed episode."""
    actions = "\n".join(action_items)
    processed_at = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO episodes
                (url, title, transcript, summary, action_items, feed_id, status, published, processed_at, channel)
            VALUES (?, ?, ?, ?, ?, ?, 'complete', ?, ?, ?)
            """,
            (url, title, transcript, summary, actions, feed_id, published, processed_at, channel),
        )
        conn.commit()


def queue_episode(
    url: str,
    title: str,
    feed_id: int,
    published: str | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Mark an episode as awaiting background processing."""
    with sqlite3.connect(db_path) as conn:
        # Insert only if we haven't seen this URL before
        conn.execute(
            """
            INSERT OR IGNORE INTO episodes (url, title, feed_id, status, published)
            VALUES (?, ?, ?, 'queued', ?)
            """,
            (url, title, feed_id, published),
        )
        conn.commit()


def update_episode_status(url: str, status: str, db_path: str = DB_PATH) -> None:
    """Update the processing status for an episode."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE episodes SET status = ? WHERE url = ?",
            (status, url),
        )  # simple status update used by the worker thread
        conn.commit()


def get_episode_by_id(episode_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve an episode by its database ID."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM episodes WHERE id = ?", (episode_id,))
        return cur.fetchone()


def delete_episode_by_id(episode_id: int, db_path: str = DB_PATH) -> None:
    """Delete an episode and all its associated articles and tickets."""
    with sqlite3.connect(db_path) as conn:
        # Delete associated tickets
        conn.execute("DELETE FROM jira_tickets WHERE episode_id = ?", (episode_id,))
        # Delete associated articles
        conn.execute("DELETE FROM articles WHERE episode_id = ?", (episode_id,))
        # Delete the episode
        conn.execute("DELETE FROM episodes WHERE id = ?", (episode_id,))
        conn.commit()


def delete_episodes_bulk(episode_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple episodes and all their associated data. Returns count deleted."""
    if not episode_ids:
        return 0
    placeholders = ",".join("?" * len(episode_ids))
    with sqlite3.connect(db_path) as conn:
        # Delete associated tickets
        conn.execute(
            f"DELETE FROM jira_tickets WHERE episode_id IN ({placeholders})",
            episode_ids,
        )
        # Delete associated articles
        conn.execute(
            f"DELETE FROM articles WHERE episode_id IN ({placeholders})",
            episode_ids,
        )
        # Delete the episodes
        cur = conn.execute(
            f"DELETE FROM episodes WHERE id IN ({placeholders})",
            episode_ids,
        )
        conn.commit()
        return cur.rowcount


def reset_episode_for_reprocess(episode_id: int, db_path: str = DB_PATH) -> None:
    """Clear episode data to prepare for reprocessing."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE episodes 
            SET transcript = NULL, summary = NULL, action_items = NULL, 
                status = 'queued', processed_at = NULL
            WHERE id = ?
            """,
            (episode_id,),
        )
        conn.commit()


def list_episodes(feed_id: int, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return all episodes belonging to a particular feed."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM episodes WHERE feed_id = ? ORDER BY id",
            (feed_id,),
        )
        return cur.fetchall()


def list_all_episodes(order_by: str = "id", db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """List episodes from all feeds ordered by the provided column."""
    valid = {"id", "published", "processed_at"}
    column = order_by if order_by in valid else "id"
    direction = "DESC" if column in {"published", "processed_at"} else "ASC"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(f"SELECT * FROM episodes ORDER BY {column} {direction}")
        return cur.fetchall()


def get_youtube_episodes_missing_channel(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return YouTube episodes that have no channel value yet."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT id, url FROM episodes
            WHERE channel IS NULL
              AND (url LIKE '%youtube.com%' OR url LIKE '%youtu.be%')
            """
        )
        return cur.fetchall()


def set_episode_channel(episode_id: int, channel: str, db_path: str = DB_PATH) -> None:
    """Set the channel name on an existing episode."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE episodes SET channel = ? WHERE id = ?",
            (channel, episode_id),
        )
        conn.commit()


def add_ticket(
    episode_id: int,
    action_item: str,
    ticket_key: str,
    ticket_url: str,
    db_path: str = DB_PATH,
) -> None:
    """Save a JIRA ticket associated with an episode."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO jira_tickets (episode_id, action_item, ticket_key, ticket_url)
            VALUES (?, ?, ?, ?)
            """,
            (episode_id, action_item, ticket_key, ticket_url),
        )
        conn.commit()


def list_tickets(
    episode_id: Optional[int] | None = None, db_path: str = DB_PATH
) -> List[sqlite3.Row]:
    """List all JIRA tickets or those for a specific episode."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        # Build a query that joins ticket info with episode context
        columns = (
            "jt.*, e.title AS episode_title, e.summary AS episode_summary,"
            " e.url AS episode_url, e.feed_id AS feed_id, e.published AS published"
        )
        if episode_id is None:
            # All tickets across every episode
            cur = conn.execute(
                f"""
                SELECT {columns}
                FROM jira_tickets jt
                JOIN episodes e ON jt.episode_id = e.id
                ORDER BY jt.id
                """
            )
        else:
            # Only tickets for a specific episode
            cur = conn.execute(
                f"""
                SELECT {columns}
                FROM jira_tickets jt
                JOIN episodes e ON jt.episode_id = e.id
                WHERE jt.episode_id = ?
                ORDER BY jt.id
                """,
                (episode_id,),
            )
        return cur.fetchall()


def delete_ticket(ticket_id: int, db_path: str = DB_PATH) -> bool:
    """Delete a JIRA ticket by its ID. Returns True if deleted."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM jira_tickets WHERE id = ?", (ticket_id,))
        conn.commit()
        return cur.rowcount > 0


def delete_tickets_bulk(ticket_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple JIRA tickets by their IDs. Returns count deleted."""
    if not ticket_ids:
        return 0
    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" for _ in ticket_ids)
        cur = conn.execute(
            f"DELETE FROM jira_tickets WHERE id IN ({placeholders})",
            ticket_ids,
        )
        conn.commit()
        return cur.rowcount


def add_article(
    episode_id: Optional[int],
    topic: str,
    style: str,
    content: str,
    db_path: str = DB_PATH,
    brief_id: Optional[int] = None,
    brief_run_id: Optional[int] = None,
    source_type: Optional[str] = None,
    brand_id: Optional[int] = None,
) -> int:
    """Save a generated article and return its id.

    ``episode_id`` may be ``None`` for agent-generated articles that are not
    tied to a podcast/RSS episode. ``brief_id``/``brief_run_id``/``source_type``
    tag drafts produced by the content agent. ``brand_id`` is the brand it was
    written as (see BRAND_NONE below), so its promo posts and edits stay in it.
    """
    created_at = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO articles (episode_id, topic, style, content, created_at, brief_id, brief_run_id, source_type, brand_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (episode_id, topic, style, content, created_at, brief_id, brief_run_id, source_type, brand_id),
        )
        conn.commit()
        return cur.lastrowid


def get_article(article_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve a single article by its id."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT a.*, e.title AS episode_title, e.url AS episode_url, e.feed_id,
                   f.title AS podcast_title, f.url AS podcast_url
            FROM articles a
            LEFT JOIN episodes e ON a.episode_id = e.id
            LEFT JOIN feeds f ON e.feed_id = f.id
            WHERE a.id = ?
            """,
            (article_id,),
        )
        return cur.fetchone()


def update_article(
    article_id: int,
    topic: str | None = None,
    style: str | None = None,
    content: str | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update an existing article's fields."""
    with sqlite3.connect(db_path) as conn:
        # Build update query dynamically based on provided fields
        updates = []
        params = []
        if topic is not None:
            updates.append("topic = ?")
            params.append(topic)
        if style is not None:
            updates.append("style = ?")
            params.append(style)
        if content is not None:
            updates.append("content = ?")
            params.append(content)
        
        if updates:
            params.append(article_id)
            conn.execute(
                f"UPDATE articles SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.commit()


def delete_article(article_id: int, db_path: str = DB_PATH) -> None:
    """Delete an article and its social posts by its id."""
    with sqlite3.connect(db_path) as conn:
        # Delete associated social posts first
        conn.execute("DELETE FROM social_posts WHERE article_id = ?", (article_id,))
        conn.execute("DELETE FROM articles WHERE id = ?", (article_id,))
        conn.commit()


def list_articles(
    episode_id: Optional[int] = None, db_path: str = DB_PATH
) -> List[sqlite3.Row]:
    """List articles, optionally filtered by episode."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if episode_id is None:
            cur = conn.execute(
                """
                SELECT a.*, e.title AS episode_title, e.url AS episode_url, e.feed_id,
                       f.title AS podcast_title
                FROM articles a
                LEFT JOIN episodes e ON a.episode_id = e.id
                LEFT JOIN feeds f ON e.feed_id = f.id
                ORDER BY a.created_at DESC
                """
            )
        else:
            cur = conn.execute(
                """
                SELECT a.*, e.title AS episode_title, e.url AS episode_url, e.feed_id,
                       f.title AS podcast_title
                FROM articles a
                LEFT JOIN episodes e ON a.episode_id = e.id
                LEFT JOIN feeds f ON e.feed_id = f.id
                WHERE a.episode_id = ?
                ORDER BY a.created_at DESC
                """,
                (episode_id,),
            )
        return cur.fetchall()


# --- Social Posts Functions ---


def add_social_post(
    article_id: int,
    platform: str,
    content: str,
    image_url: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Save a generated social media post and return its id."""
    created_at = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO social_posts (article_id, platform, content, image_url, created_at, used)
            VALUES (?, ?, ?, ?, ?, 0)
            """,
            (article_id, platform, content, image_url, created_at),
        )
        conn.commit()
        return cur.lastrowid


def list_social_posts(
    article_id: Optional[int] = None, db_path: str = DB_PATH
) -> List[sqlite3.Row]:
    """List social posts, optionally filtered by article."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if article_id is None:
            cur = conn.execute(
                """
                SELECT sp.*, a.topic AS article_topic
                FROM social_posts sp
                JOIN articles a ON sp.article_id = a.id
                ORDER BY sp.created_at DESC
                """
            )
        else:
            cur = conn.execute(
                """
                SELECT sp.*, a.topic AS article_topic
                FROM social_posts sp
                JOIN articles a ON sp.article_id = a.id
                WHERE sp.article_id = ?
                ORDER BY sp.platform, sp.id
                """,
                (article_id,),
            )
        return cur.fetchall()


def get_social_post(post_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve a single social post by its id, including the article topic."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT sp.*, a.topic AS article_topic
            FROM social_posts sp
            LEFT JOIN articles a ON sp.article_id = a.id
            WHERE sp.id = ?
            """,
            (post_id,),
        )
        return cur.fetchone()


def delete_social_post(post_id: int, db_path: str = DB_PATH) -> None:
    """Delete a social post by its id."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM social_posts WHERE id = ?", (post_id,))
        conn.commit()


def delete_social_posts_bulk(post_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple social posts. Returns count deleted."""
    if not post_ids:
        return 0
    placeholders = ",".join("?" * len(post_ids))
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"DELETE FROM social_posts WHERE id IN ({placeholders})",
            post_ids,
        )
        conn.commit()
        return cur.rowcount


def delete_social_posts_for_article(article_id: int, db_path: str = DB_PATH) -> int:
    """Delete all social posts for an article. Returns count deleted."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM social_posts WHERE article_id = ?",
            (article_id,),
        )
        conn.commit()
        return cur.rowcount


def mark_social_post_used(post_id: int, used: bool = True, db_path: str = DB_PATH) -> None:
    """Mark a social post as used or unused."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE social_posts SET used = ? WHERE id = ?",
            (1 if used else 0, post_id),
        )
        conn.commit()


def update_social_post(post_id: int, content: str, db_path: str = DB_PATH) -> None:
    """Update the content of a social post."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE social_posts SET content = ? WHERE id = ?",
            (content, post_id),
        )
        conn.commit()


def bulk_replace_post_content(
    find_text: str,
    replace_text: str,
    post_type: str,
    case_sensitive: bool = False,
    whole_word: bool = False,
    post_ids: Optional[List[int]] = None,
    excluded_matches: Optional[Dict[str, bool]] = None,
    db_path: str = DB_PATH,
) -> int:
    """Replace text in posts of a given type, optionally filtered by post IDs.
    
    Args:
        find_text: The text to search for
        replace_text: The text to replace with
        post_type: 'social' for social_posts or 'standalone' for standalone_posts
        case_sensitive: Whether to do case-sensitive matching
        whole_word: Whether to match whole words only
        post_ids: Optional list of post IDs to limit replacement to
        excluded_matches: Optional dict of excluded matches {"postId-matchIndex": True}
        
    Returns:
        Number of posts that were modified
    """
    import re
    
    table_name = "social_posts" if post_type == "social" else "standalone_posts"
    excluded_matches = excluded_matches or {}
    
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        
        # Get posts with their content, optionally filtered by post_ids
        if post_ids:
            placeholders = ",".join("?" for _ in post_ids)
            cur = conn.execute(
                f"SELECT id, content FROM {table_name} WHERE id IN ({placeholders})",
                post_ids
            )
        else:
            cur = conn.execute(f"SELECT id, content FROM {table_name}")
        posts = cur.fetchall()
        
        affected_count = 0
        flags = 0 if case_sensitive else re.IGNORECASE
        
        # Build pattern with optional word boundaries
        if whole_word:
            pattern = re.compile(r'\b' + re.escape(find_text) + r'\b', flags)
        else:
            pattern = re.compile(re.escape(find_text), flags)
        
        for post in posts:
            post_id = post['id']
            content = post['content'] or ''
            
            # Check if any matches in this post are NOT excluded
            matches = list(pattern.finditer(content))
            if not matches:
                continue
            
            # If there are excluded matches for this post, do selective replacement
            has_exclusions = any(f"{post_id}-{i+1}" in excluded_matches for i in range(len(matches)))
            
            if has_exclusions:
                # Do selective replacement - replace only non-excluded matches
                new_content = []
                last_end = 0
                for i, match in enumerate(matches):
                    match_key = f"{post_id}-{i+1}"
                    # Add content before this match
                    new_content.append(content[last_end:match.start()])
                    # Add either replacement or original based on exclusion
                    if match_key in excluded_matches:
                        new_content.append(match.group())  # Keep original
                    else:
                        new_content.append(replace_text)  # Replace
                    last_end = match.end()
                # Add remaining content after last match
                new_content.append(content[last_end:])
                new_content = ''.join(new_content)
            else:
                # No exclusions, replace all matches. The lambda keeps the
                # replacement literal: re.sub would read backslash escapes in
                # a plain string, so a typed "\n" became a newline and "\1" or
                # a trailing backslash raised. The selective branch above
                # already appends replace_text as-is; this matches it, and what
                # the Find & Replace preview shows.
                new_content = pattern.sub(lambda _: replace_text, content)
            
            if new_content != content:
                conn.execute(
                    f"UPDATE {table_name} SET content = ? WHERE id = ?",
                    (new_content, post_id),
                )
                affected_count += 1
        
        conn.commit()
    
    return affected_count


# ---------------------------------------------------------------------------
# Platform tokens
#
# A token row belongs to a social_accounts row, so a platform can hold as many
# logins as the user connects. Every accessor takes an optional ``account_id``
# and, when it is left out, falls back to that platform's default account,
# which is what keeps the call sites written before multi-account existed
# behaving exactly as they did.
#
# The five platforms differ only in which columns they store, so the shape of
# save/get/update/delete lives here once and each platform's public function is
# a thin wrapper naming its own fields.
# ---------------------------------------------------------------------------


def _token_table(platform: str) -> str:
    return _TOKEN_IDENTITY[platform]["table"]


def _resolve_token_account(conn: sqlite3.Connection, platform: str, account_id=None):
    """The account id a token operation should act on, or None."""
    if account_id:
        row = conn.execute(
            "SELECT id FROM social_accounts WHERE id = ? AND platform = ?",
            (int(account_id), platform),
        ).fetchone()
        return row[0] if row else None
    return _default_account_id(conn, platform)


def _get_token(platform: str, account_id=None, db_path: str = DB_PATH):
    """One account's token row, or None.

    Without an ``account_id`` this is the platform's default account. A token
    row written before accounts existed and not yet migrated still answers, so
    a half-upgraded database keeps posting.
    """
    table = _token_table(platform)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        resolved = _resolve_token_account(conn, platform, account_id)
        if account_id:
            # A named account answers only with its own credentials. An id that
            # is unknown, was disconnected, or belongs to another platform is
            # not connected, and handing back the default account's token
            # instead would publish to the wrong place.
            if not resolved:
                return None
            return conn.execute(
                f"SELECT * FROM {table} WHERE account_id = ?", (resolved,)
            ).fetchone()
        if resolved:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE account_id = ?", (resolved,)
            ).fetchone()
            if row:
                return row
        return conn.execute(f"SELECT * FROM {table} LIMIT 1").fetchone()


def _save_token(
    platform: str,
    fields: dict,
    identity: dict,
    account_id=None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Store a token against the account it belongs to; returns the token row id.

    ``identity`` carries the platform's own id for the login plus its display
    fields. A login already connected is refreshed in place; a login that is new
    to this platform gets its own account, which is how a second LinkedIn stops
    overwriting the first.

    ``new_login`` says the caller knows this is a login being added rather than
    one being refreshed. It only matters when the platform returned no identity:
    there is then nothing to tell two logins apart by, so without it they share
    one placeholder, and with it each gets a placeholder of its own.
    """
    now = datetime.utcnow().isoformat(timespec="seconds")
    table = _token_table(platform)
    external_id = str(identity.get("external_id") or "").strip()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if not external_id:
            # The platform did not hand back an id (LinkedIn without the profile
            # scope, a Facebook login with no Page yet). There is nothing to
            # match this login against, so it must not be matched against a
            # real account: the previous fallback here was the platform's
            # default account, which meant a second login with no identity
            # overwrote the first account's token and blanked its member URN.
            #
            # It lands on a named account if the caller named one. Failing that,
            # a login the caller knows is being added (``new_login``) gets a
            # placeholder of its own, so two of them cannot overwrite each other.
            # Only when the caller cannot say does it fall back to the platform's
            # shared placeholder, reused rather than minted afresh on every
            # retry. That fallback can cost one unconfigured login another; it
            # can never touch a real account.
            named = None
            if account_id:
                named = conn.execute(
                    "SELECT id FROM social_accounts WHERE id = ? AND platform = ?",
                    (int(account_id), platform),
                ).fetchone()
            if named:
                target = named["id"]
            elif new_login:
                target = _upsert_account_row(
                    conn, platform=platform,
                    external_id=f"pending:{platform}:{secrets.token_hex(4)}",
                    display_name=identity.get("display_name"),
                    handle=identity.get("handle"),
                    avatar_url=identity.get("avatar_url"),
                    now=now,
                )
            else:
                placeholder = conn.execute(
                    "SELECT external_id FROM social_accounts "
                    "WHERE platform = ? AND external_id LIKE 'pending:%' "
                    "AND status != 'removed' ORDER BY id LIMIT 1",
                    (platform,),
                ).fetchone()
                target = _upsert_account_row(
                    conn, platform=platform,
                    external_id=(placeholder["external_id"] if placeholder
                                 else f"pending:{platform}"),
                    display_name=identity.get("display_name"),
                    handle=identity.get("handle"),
                    avatar_url=identity.get("avatar_url"),
                    now=now,
                )
        else:
            existing = conn.execute(
                "SELECT id FROM social_accounts WHERE platform = ? AND external_id = ?",
                (platform, external_id),
            ).fetchone()
            if not existing and account_id:
                # Re-authorising a named account whose id we only learn now
                # (a placeholder growing up into a real login).
                named = conn.execute(
                    "SELECT id FROM social_accounts WHERE id = ? AND platform = ?",
                    (int(account_id), platform),
                ).fetchone()
                if named:
                    conn.execute(
                        "UPDATE social_accounts SET external_id = ?, updated_at = ? "
                        "WHERE id = ?",
                        (external_id, now, named["id"]),
                    )
            target = _upsert_account_row(
                conn, platform=platform, external_id=external_id,
                display_name=identity.get("display_name"),
                handle=identity.get("handle"),
                avatar_url=identity.get("avatar_url"),
                now=now,
            )

        columns = list(fields.keys())
        row = conn.execute(
            f"SELECT id FROM {table} WHERE account_id = ?", (target,)
        ).fetchone()
        if row:
            assignments = ", ".join(f"{c} = ?" for c in columns)
            conn.execute(
                f"UPDATE {table} SET {assignments}, updated_at = ? WHERE id = ?",
                [fields[c] for c in columns] + [now, row["id"]],
            )
            conn.commit()
            return row["id"]

        placeholders = ", ".join("?" for _ in columns)
        cur = conn.execute(
            f"INSERT INTO {table} ({', '.join(columns)}, account_id, "
            f"created_at, updated_at) VALUES ({placeholders}, ?, ?, ?)",
            [fields[c] for c in columns] + [target, now, now],
        )
        conn.commit()
        return cur.lastrowid


def _update_token(
    platform: str, fields: dict, account_id=None, db_path: str = DB_PATH
) -> bool:
    """Write columns on one account's token row. False if it has none.

    Scoped to a single row on purpose: the pre-multi-account version of this
    updated every row in the table, which would now rewrite one account's
    credentials with another's after a refresh.
    """
    if not fields:
        return False
    now = datetime.utcnow().isoformat(timespec="seconds")
    table = _token_table(platform)
    columns = list(fields.keys())
    assignments = ", ".join(f"{c} = ?" for c in columns)
    params = [fields[c] for c in columns] + [now]
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        resolved = _resolve_token_account(conn, platform, account_id)
        if account_id and not resolved:
            return False
        if resolved:
            cur = conn.execute(
                f"UPDATE {table} SET {assignments}, updated_at = ? WHERE account_id = ?",
                params + [resolved],
            )
            if cur.rowcount:
                conn.commit()
                return True
            if account_id:
                return False
        # Not migrated yet: there is only one row and it is the only candidate.
        cur = conn.execute(
            f"UPDATE {table} SET {assignments}, updated_at = ? "
            f"WHERE id = (SELECT id FROM {table} LIMIT 1)",
            params,
        )
        conn.commit()
        return cur.rowcount > 0


def _delete_token(platform: str, account_id=None, db_path: str = DB_PATH) -> None:
    """Disconnect one account, or the platform's default when none is named.

    Only the named account goes. The platform's other logins keep their tokens,
    which is the difference between disconnecting an account and disconnecting
    a platform.
    """
    table = _token_table(platform)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        resolved = _resolve_token_account(conn, platform, account_id)
    if resolved:
        delete_social_account(resolved, db_path=db_path)
        return
    if account_id:
        # Naming an account that is already gone disconnects nothing. Falling
        # through here would wipe the platform's other logins as well.
        return
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"DELETE FROM {table}")
        conn.commit()


def _is_placeholder(conn: sqlite3.Connection, account_id: int) -> bool:
    """True for an account that has a login but no identity yet."""
    row = conn.execute(
        "SELECT external_id FROM social_accounts WHERE id = ?", (account_id,)
    ).fetchone()
    return bool(row) and str(row[0] or "").startswith("pending:")


def _identity_conflict(platform: str, account_id: int, external_id,
                       db_path: str = DB_PATH) -> bool:
    """True when giving this account that identity would collide with another.

    A placeholder never conflicts: its identity is unknown, so learning it is
    either a new account or a re-authorisation of one that already exists, and
    ``_sync_account_identity`` merges the second case. A real account is
    different. Moving it onto an identity another account already holds would
    leave two accounts publishing as one login, so the configure screens refuse
    that up front instead of half-applying it.
    """
    if not external_id:
        return False
    with sqlite3.connect(db_path) as conn:
        if _is_placeholder(conn, account_id):
            return False
        other = conn.execute(
            "SELECT id FROM social_accounts "
            "WHERE platform = ? AND external_id = ? AND id != ?",
            (platform, str(external_id), account_id),
        ).fetchone()
        return other is not None


def account_id_for_token(platform: str, token_id: int,
                         db_path: str = DB_PATH) -> Optional[int]:
    """The account a saved token row belongs to.

    The save functions return the token row id, but a redirect to a configure
    screen has to name the account, and the two are not the same number. Without
    this the screen falls back to the platform's default account, which is
    exactly the wrong one when the login that just connected is a second.
    """
    table = _token_table(platform)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            f"SELECT account_id FROM {table} WHERE id = ?", (token_id,)
        ).fetchone()
    return row[0] if row else None


def identity_in_use(platform: str, external_id, account_id: int | None = None,
                    db_path: str = DB_PATH) -> bool:
    """True when saving this identity onto the account would collide.

    The check the configure screens run before saving, so they can say why
    instead of reporting a generic failure. ``account_id`` left out means the
    platform's default account, like every other accessor here.
    """
    target = _token_account_id(platform, account_id, db_path=db_path)
    return bool(target) and _identity_conflict(
        platform, target, external_id, db_path=db_path)


def _merge_placeholder(conn: sqlite3.Connection, platform: str,
                       source_id: int, survivor_id: int, now: str) -> None:
    """Fold a placeholder into the account it turned out to be.

    This is the re-authorisation case. A login that returns no profile gets a
    fresh placeholder every time it is re-authorised, and configuring it with
    the member id the user already had lands on an account that exists. The
    placeholder holds the newest credentials, so they replace the survivor's,
    and everything that pointed at the placeholder is repointed rather than
    orphaned.
    """
    table = _token_table(platform)
    conn.execute(f"DELETE FROM {table} WHERE account_id = ?", (survivor_id,))
    conn.execute(
        f"UPDATE {table} SET account_id = ?, updated_at = ? WHERE account_id = ?",
        (survivor_id, now, source_id),
    )
    for tbl in ("standalone_posts", "social_posts", "scheduled_posts"):
        conn.execute(
            f"UPDATE {tbl} SET account_id = ? WHERE account_id = ?",
            (survivor_id, source_id),
        )
    conn.execute(
        "UPDATE social_accounts SET brand_id = "
        "(SELECT brand_id FROM social_accounts WHERE id = ?) WHERE id = ? AND brand_id IS NULL",
        (source_id, survivor_id),
    )
    conn.execute("DELETE FROM social_accounts WHERE id = ?", (source_id,))
    has_default = conn.execute(
        "SELECT 1 FROM social_accounts "
        "WHERE platform = ? AND is_default = 1 AND status != 'removed'",
        (platform,),
    ).fetchone()
    if not has_default:
        conn.execute(
            "UPDATE social_accounts SET is_default = 1 WHERE id = ?", (survivor_id,)
        )


def _sync_account_identity(
    platform: str,
    account_id: int,
    external_id: str | None = None,
    display_name: str | None = None,
    handle: str | None = None,
    db_path: str = DB_PATH,
) -> int:
    """Push a hand-entered identity back onto the account record.

    The configure screens exist because some platforms will not hand back an id
    over OAuth. What the user types there has to reach the account row too, or
    the accounts list keeps showing "needs configuration" for a login that works.

    Returns the id of the account the identity ended up on. That is
    ``account_id`` unless it was a placeholder whose identity already belongs to
    another account, in which case the placeholder is merged into that one.
    """
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        target = account_id
        if external_id:
            other = conn.execute(
                "SELECT id FROM social_accounts "
                "WHERE platform = ? AND external_id = ? AND id != ?",
                (platform, str(external_id), account_id),
            ).fetchone()
            if other and _is_placeholder(conn, account_id):
                _merge_placeholder(conn, platform, account_id, other[0], now)
                target = other[0]
                external_id = None  # the survivor already holds it
            elif other:
                # A real account is never merged away. Callers are expected to
                # have refused via _identity_conflict first, so reaching here
                # means leaving the record exactly as it is.
                external_id = None

        sets, params = ["updated_at = ?"], [now]
        if external_id:
            sets.insert(0, "external_id = ?")
            params.insert(0, str(external_id))
        for column, value in (("display_name", display_name), ("handle", handle)):
            if value:
                sets.insert(0, f"{column} = ?")
                params.insert(0, value)
        params.append(target)
        conn.execute(
            f"UPDATE social_accounts SET {', '.join(sets)} WHERE id = ?", params
        )
        conn.commit()
        return target


def _token_account_id(platform: str, account_id=None, db_path: str = DB_PATH):
    """The account id a token write landed on, for identity sync."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _resolve_token_account(conn, platform, account_id)


# --- LinkedIn Token Functions ---


def save_linkedin_token(
    access_token: str,
    expires_at: str,
    member_id: str,
    user_urn: str,
    display_name: str | None = None,
    email: str | None = None,
    refresh_token: str | None = None,
    account_id: int | None = None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Save or update LinkedIn OAuth tokens. Returns the token record id."""
    return _save_token(
        "linkedin",
        {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": expires_at,
            "member_id": member_id,
            "user_urn": user_urn,
            "display_name": display_name,
            "email": email,
        },
        identity={
            "external_id": member_id,
            "display_name": display_name,
            "handle": email,
        },
        account_id=account_id,
        new_login=new_login,
        db_path=db_path,
    )


def get_linkedin_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The LinkedIn token for one account (default account when unnamed)."""
    return _get_token("linkedin", account_id=account_id, db_path=db_path)


def delete_linkedin_token(account_id: int | None = None, db_path: str = DB_PATH) -> None:
    """Disconnect one LinkedIn account (the default when unnamed)."""
    _delete_token("linkedin", account_id=account_id, db_path=db_path)


def update_linkedin_token(
    access_token: str,
    expires_at: str,
    refresh_token: str | None = None,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the access token after a refresh."""
    fields = {"access_token": access_token, "expires_at": expires_at}
    if refresh_token:
        fields["refresh_token"] = refresh_token
    _update_token("linkedin", fields, account_id=account_id, db_path=db_path)


def update_linkedin_member_urn(
    member_id: str,
    user_urn: str | None = None,
    display_name: str | None = None,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> bool:
    """Manually update the member ID and URN for LinkedIn posting.

    This is useful when the user only has w_member_social scope
    and profile endpoints don't work.

    Returns True if updated successfully.
    """
    if user_urn is None:
        user_urn = f"urn:li:person:{member_id}"
    fields = {"member_id": member_id, "user_urn": user_urn}
    if display_name:
        fields["display_name"] = display_name
    target = _token_account_id("linkedin", account_id, db_path=db_path)
    if target and _identity_conflict("linkedin", target, member_id, db_path=db_path):
        return False
    updated = _update_token("linkedin", fields, account_id=account_id, db_path=db_path)
    if updated and target:
        _sync_account_identity(
            "linkedin", target, external_id=member_id,
            display_name=display_name, db_path=db_path,
        )
    return updated


# --- Threads Token Functions ---


def save_threads_token(
    access_token: str,
    expires_at: str,
    user_id: str,
    username: str,
    display_name: str | None = None,
    profile_picture_url: str | None = None,
    account_id: int | None = None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Save or update Threads OAuth tokens. Returns the token record id."""
    return _save_token(
        "threads",
        {
            "access_token": access_token,
            "expires_at": expires_at,
            "user_id": user_id,
            "username": username,
            "display_name": display_name,
            "profile_picture_url": profile_picture_url,
        },
        identity={
            "external_id": user_id,
            "display_name": display_name or username,
            "handle": username,
            "avatar_url": profile_picture_url,
        },
        account_id=account_id,
        new_login=new_login,
        db_path=db_path,
    )


def get_threads_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The Threads token for one account (default account when unnamed)."""
    return _get_token("threads", account_id=account_id, db_path=db_path)


def delete_threads_token(account_id: int | None = None, db_path: str = DB_PATH) -> None:
    """Disconnect one Threads account (the default when unnamed)."""
    _delete_token("threads", account_id=account_id, db_path=db_path)


def update_threads_token(
    access_token: str,
    expires_at: str,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the access token after a refresh."""
    _update_token(
        "threads",
        {"access_token": access_token, "expires_at": expires_at},
        account_id=account_id,
        db_path=db_path,
    )


def update_threads_user_info(
    user_id: str,
    username: str | None = None,
    display_name: str | None = None,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> bool:
    """Update Threads user info fields manually (user_id, username, display_name).

    Returns True if a record was updated, False if no token exists.
    """
    fields = {"user_id": user_id}
    if username:
        fields["username"] = username
    if display_name:
        fields["display_name"] = display_name
    target = _token_account_id("threads", account_id, db_path=db_path)
    if target and _identity_conflict("threads", target, user_id, db_path=db_path):
        return False
    updated = _update_token("threads", fields, account_id=account_id, db_path=db_path)
    if updated and target:
        _sync_account_identity(
            "threads", target, external_id=user_id,
            display_name=display_name, handle=username, db_path=db_path,
        )
    return updated


# --- Instagram Token Functions ---


def save_instagram_token(
    access_token: str,
    expires_at: str,
    user_id: str,
    username: str,
    ig_user_id: str | None = None,
    display_name: str | None = None,
    profile_picture_url: str | None = None,
    account_type: str | None = None,
    account_id: int | None = None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Save or update Instagram OAuth tokens. Returns the token record id."""
    return _save_token(
        "instagram",
        {
            "access_token": access_token,
            "expires_at": expires_at,
            "user_id": user_id,
            "ig_user_id": ig_user_id,
            "username": username,
            "display_name": display_name,
            "profile_picture_url": profile_picture_url,
            "account_type": account_type,
        },
        identity={
            # Publishing goes through the IG user id, so that is the account.
            "external_id": ig_user_id or user_id,
            "display_name": display_name or username,
            "handle": username,
            "avatar_url": profile_picture_url,
        },
        account_id=account_id,
        new_login=new_login,
        db_path=db_path,
    )


def get_instagram_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The Instagram token for one account (default account when unnamed)."""
    return _get_token("instagram", account_id=account_id, db_path=db_path)


def delete_instagram_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> None:
    """Disconnect one Instagram account (the default when unnamed)."""
    _delete_token("instagram", account_id=account_id, db_path=db_path)


def update_instagram_token(
    access_token: str,
    expires_at: str,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the access token after a refresh."""
    _update_token(
        "instagram",
        {"access_token": access_token, "expires_at": expires_at},
        account_id=account_id,
        db_path=db_path,
    )


def update_instagram_user_info(
    user_id: str,
    username: str | None = None,
    display_name: str | None = None,
    ig_user_id: str | None = None,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> bool:
    """Update Instagram user info fields manually.

    Returns True if a record was updated, False if no token exists.
    """
    fields = {"user_id": user_id}
    for column, value in (("username", username), ("display_name", display_name),
                          ("ig_user_id", ig_user_id)):
        if value:
            fields[column] = value
    target = _token_account_id("instagram", account_id, db_path=db_path)
    if target and _identity_conflict(
            "instagram", target, ig_user_id or user_id, db_path=db_path):
        return False
    updated = _update_token("instagram", fields, account_id=account_id, db_path=db_path)
    if updated and target:
        _sync_account_identity(
            "instagram", target, external_id=ig_user_id or user_id,
            display_name=display_name, handle=username, db_path=db_path,
        )
    return updated


# --- YouTube: its tokens, and what a post says and became there ---


def _init_youtube_tables(conn) -> None:
    """Create the YouTube token table and the two columns a YouTube post has. Safe to repeat.

    ``youtube_options`` is what the owner chose ({title, privacy, made_for_kids}).
    ``youtube_state`` is where the upload stands: {session, size, print} once one has
    begun, {id, url, privacy, asked, processing, problem} once the video is up. An upload
    that has begun is in a table of its own: whoever has its address can send to it, and
    a post's columns are shown on pages.
    """
    conn.execute("CREATE TABLE IF NOT EXISTS youtube_uploads (post_id INTEGER PRIMARY KEY, begun TEXT NOT NULL)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS youtube_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            access_token TEXT,
            refresh_token TEXT,
            expires_at TEXT,
            channel_id TEXT,
            title TEXT,
            handle TEXT,
            thumbnail_url TEXT,
            checked_at TEXT,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    have = {row[1] for row in conn.execute("PRAGMA table_info(standalone_posts)")}
    for name in ("youtube_options", "youtube_state"):
        if have and name not in have:
            conn.execute(f"ALTER TABLE standalone_posts ADD COLUMN {name} TEXT")


def save_youtube_token(access_token: str, refresh_token: str, expires_at: str, channel: dict, account_id: int | None = None,
                       db_path: str = DB_PATH) -> int:
    """Save or update the sign-in of one channel (``{id, title, handle, thumbnail}``). Returns the token record id."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    return _save_token(
        "youtube",
        {"access_token": access_token, "refresh_token": refresh_token, "expires_at": expires_at, "channel_id": channel["id"],
         "title": channel["title"], "handle": channel["handle"], "thumbnail_url": channel["thumbnail"], "checked_at": now},
        identity={"external_id": channel["id"], "display_name": channel["title"], "handle": channel["handle"],
                  "avatar_url": channel["thumbnail"]},
        account_id=account_id, db_path=db_path)


def get_youtube_token(account_id: int | None = None, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """The YouTube token for one channel (the default one when unnamed)."""
    return _get_token("youtube", account_id=account_id, db_path=db_path)


def update_youtube_token(account_id: int | None = None, db_path: str = DB_PATH, **fields) -> bool:
    """Write the given token columns after a refresh."""
    allowed = {"access_token", "refresh_token", "expires_at", "checked_at"}
    return _update_token("youtube", {k: v for k, v in fields.items() if k in allowed}, account_id=account_id, db_path=db_path)


def delete_youtube_token(account_id: int | None = None, db_path: str = DB_PATH) -> None:
    """Disconnect one YouTube channel (the default when unnamed)."""
    _delete_token("youtube", account_id=account_id, db_path=db_path)


def get_youtube_details(post_id: int | None, db_path: str = DB_PATH) -> tuple:
    """``(options, state)`` of a saved post on YouTube, each a dict and empty when there is none."""
    if not post_id:
        return {}, {}
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT youtube_options, COALESCE(u.begun, youtube_state) FROM standalone_posts p "
                           "LEFT JOIN youtube_uploads u ON u.post_id = p.id WHERE p.id = ?", (post_id,)).fetchone()
    found = [_json_or(value, {}) for value in row or (None, None)]
    return tuple(value if isinstance(value, dict) else {} for value in found)


def set_youtube_options(post_ids: Iterable[int], options: dict, db_path: str = DB_PATH) -> None:
    """Keep what the owner chose for a post's YouTube rows."""
    with sqlite3.connect(db_path) as conn:
        conn.executemany("UPDATE standalone_posts SET youtube_options = ? WHERE id = ? AND platform = 'youtube'",
                         [(json.dumps(options), post_id) for post_id in post_ids])
        conn.commit()


def set_youtube_state(post_id: int | None, state: dict, db_path: str = DB_PATH) -> None:
    """Keep where a post's upload stands: one that has begun, or what became of it."""
    if not post_id:
        return
    with sqlite3.connect(db_path) as conn:
        if state.get("session"):
            conn.execute("INSERT OR REPLACE INTO youtube_uploads (post_id, begun) VALUES (?, ?)", (post_id, json.dumps(state)))
        else:
            conn.execute("DELETE FROM youtube_uploads WHERE post_id = ?", (post_id,))
            conn.execute("UPDATE standalone_posts SET youtube_state = ? WHERE id = ?", (json.dumps(state), post_id))
        conn.commit()


def forget_youtube_numbers(account_id: int | None = None, older_than_days: int | None = None, db_path: str = DB_PATH) -> int:
    """Drop stored YouTube readings: a channel's, or those older than YouTube lets an app keep. Returns how many."""
    where, params = "SELECT id FROM scheduled_posts WHERE platform = 'youtube'", []
    if account_id is not None:
        where += " AND account_id = ?"
        params.append(account_id)
    sql = f"DELETE FROM post_metrics WHERE scheduled_post_id IN ({where})"
    if older_than_days is not None:
        sql += " AND taken_at < ?"
        params.append((datetime.utcnow() - timedelta(days=older_than_days)).isoformat(timespec="seconds"))
    with sqlite3.connect(db_path) as conn:
        count = conn.execute(sql, params).rowcount
        conn.commit()
    return count


# --- Facebook Token Functions ---


def save_facebook_token(
    access_token: str,
    expires_at: str,
    user_id: str,
    user_name: str | None = None,
    page_id: str | None = None,
    page_name: str | None = None,
    page_access_token: str | None = None,
    group_ids: str | None = None,
    account_id: int | None = None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Save or update Facebook OAuth tokens. Returns the token record id."""
    return _save_token(
        "facebook",
        {
            "access_token": access_token,
            "expires_at": expires_at,
            "user_id": user_id,
            "user_name": user_name,
            "page_id": page_id,
            "page_name": page_name,
            "page_access_token": page_access_token,
            "group_ids": group_ids,
        },
        identity={
            # A Facebook post is published by a Page, so the Page identifies the
            # account; before one is picked the login is a placeholder.
            "external_id": page_id,
            "display_name": page_name or user_name,
            "handle": page_name,
        },
        account_id=account_id,
        new_login=new_login,
        db_path=db_path,
    )


def get_facebook_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The Facebook token for one account (default account when unnamed)."""
    return _get_token("facebook", account_id=account_id, db_path=db_path)


def delete_facebook_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> None:
    """Disconnect one Facebook account (the default when unnamed)."""
    _delete_token("facebook", account_id=account_id, db_path=db_path)


def update_facebook_token(
    access_token: str,
    expires_at: str,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the access token after a refresh."""
    _update_token(
        "facebook",
        {"access_token": access_token, "expires_at": expires_at},
        account_id=account_id,
        db_path=db_path,
    )


def update_facebook_page_selection(
    page_id: str,
    page_name: str,
    page_access_token: str,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> bool:
    """Update the selected Facebook Page for posting.

    Returns True if a record was updated, False if no token exists.
    """
    target = _token_account_id("facebook", account_id, db_path=db_path)
    if target and _identity_conflict("facebook", target, page_id, db_path=db_path):
        return False
    updated = _update_token(
        "facebook",
        {"page_id": page_id, "page_name": page_name,
         "page_access_token": page_access_token},
        account_id=account_id,
        db_path=db_path,
    )
    if updated and target:
        _sync_account_identity(
            "facebook", target, external_id=page_id,
            display_name=page_name, handle=page_name, db_path=db_path,
        )
    return updated


def update_facebook_group_ids(
    group_ids: str,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> bool:
    """Update the selected Facebook Group IDs (comma-separated).

    Returns True if a record was updated, False if no token exists.
    """
    return _update_token(
        "facebook", {"group_ids": group_ids}, account_id=account_id, db_path=db_path
    )


# --- Twitter Token Functions ---


def save_twitter_token(
    access_token: str,
    refresh_token: str,
    expires_at: str,
    user_id: str,
    username: str,
    display_name: str | None = None,
    account_id: int | None = None,
    new_login: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Save or update Twitter OAuth tokens. Returns the token record id."""
    return _save_token(
        "twitter",
        {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": expires_at,
            "user_id": user_id,
            "username": username,
            "display_name": display_name,
        },
        identity={
            "external_id": user_id,
            "display_name": display_name or username,
            "handle": username,
        },
        account_id=account_id,
        new_login=new_login,
        db_path=db_path,
    )


def get_twitter_token(
    account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The X/Twitter token for one account (default account when unnamed)."""
    return _get_token("twitter", account_id=account_id, db_path=db_path)


def delete_twitter_token(account_id: int | None = None, db_path: str = DB_PATH) -> None:
    """Disconnect one X/Twitter account (the default when unnamed)."""
    _delete_token("twitter", account_id=account_id, db_path=db_path)


def update_twitter_token(
    access_token: str,
    expires_at: str,
    refresh_token: str | None = None,
    account_id: int | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the access token (and optionally refresh token) after a refresh."""
    fields = {"access_token": access_token, "expires_at": expires_at}
    if refresh_token:
        fields["refresh_token"] = refresh_token
    _update_token("twitter", fields, account_id=account_id, db_path=db_path)



# --- Scheduled Posts Functions ---


def add_scheduled_post(
    scheduled_for: str,
    post_type: str,
    social_post_id: int | None = None,
    article_id: int | None = None,
    standalone_post_id: int | None = None,
    platform: str = "linkedin",
    status: str = "pending",
    linkedin_post_urn: str | None = None,
    account_id: int | None = None,
    platform_post_id: str | None = None,
    pinned: bool = False,
    db_path: str = DB_PATH,
) -> int:
    """Add a post to the schedule queue. Returns the scheduled post id.

    ``account_id`` names which of the platform's connected logins publishes this
    entry. Left out, it is filled from the platform's default account at queue
    time so the queue row records a concrete target instead of re-deciding one
    later, which is what lets two accounts on the same platform sit in the queue
    side by side. ``platform_post_id`` is the platform's own id of a post that is
    already out, which its results are looked up by. ``pinned`` keeps the time it
    is given: nothing that re-times the queue moves it (see
    ``redistribute_scheduled_posts``).
    """
    created_at = datetime.utcnow().isoformat(timespec="seconds")
    posted_at = created_at if status == "posted" else None
    if account_id is None:
        account_id = resolve_account_id(platform, db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO scheduled_posts
                (social_post_id, article_id, standalone_post_id, post_type, platform, scheduled_for,
                 status, linkedin_post_urn, created_at, posted_at, account_id, platform_post_id, pinned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (social_post_id, article_id, standalone_post_id, post_type, platform, scheduled_for, 
             status, linkedin_post_urn, created_at, posted_at, account_id, platform_post_id,
             1 if pinned else 0),
        )
        conn.commit()
        return cur.lastrowid


def get_scheduled_post(scheduled_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Get a single scheduled post by id with joined content data."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT sp.*, 
                   soc.content AS social_content, soc.platform AS social_platform,
                   soc.image_url AS social_image_url,
                   a.topic AS article_topic, a.content AS article_content,
                   a.episode_id,
                   st.content AS standalone_content, st.platform AS standalone_platform,
                   st.image_url AS standalone_image_url,
                   st.video_url AS standalone_video_url,
                   st.slides AS standalone_slides,
                   st.ig_post_type AS standalone_ig_post_type,
                   st.ig_collaborators AS standalone_ig_collaborators,
                   st.ig_reel_tags AS standalone_ig_reel_tags,
                   st.youtube_state AS standalone_youtube_state
            FROM scheduled_posts sp
            LEFT JOIN social_posts soc ON sp.social_post_id = soc.id
            LEFT JOIN articles a ON sp.article_id = a.id
            LEFT JOIN standalone_posts st ON sp.standalone_post_id = st.id
            WHERE sp.id = ?
            """,
            (scheduled_id,),
        )
        return cur.fetchone()


def get_pending_schedules_for_social_posts(social_post_ids: List[int], db_path: str = DB_PATH) -> dict:
    """Get pending scheduled posts for a list of social post IDs.
    
    Returns a dict mapping social_post_id -> list of {platform, scheduled_for} dicts
    """
    if not social_post_ids:
        return {}
    
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in social_post_ids)
        cur = conn.execute(
            f"""
            SELECT social_post_id, platform, scheduled_for
            FROM scheduled_posts
            WHERE social_post_id IN ({placeholders})
            AND status = 'pending'
            ORDER BY scheduled_for ASC
            """,
            social_post_ids,
        )
        
        result = {}
        for row in cur.fetchall():
            post_id = row['social_post_id']
            if post_id not in result:
                result[post_id] = []
            result[post_id].append({
                'platform': row['platform'],
                'scheduled_for': row['scheduled_for'],
            })
        return result


def get_pending_schedules_for_standalone_posts(standalone_post_ids: List[int], db_path: str = DB_PATH) -> dict:
    """Get pending scheduled posts for a list of standalone post IDs.
    
    Returns a dict mapping standalone_post_id -> {platform: scheduled_for}
    """
    if not standalone_post_ids:
        return {}
    
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in standalone_post_ids)
        cur = conn.execute(
            f"""
            SELECT standalone_post_id, platform, scheduled_for
            FROM scheduled_posts
            WHERE standalone_post_id IN ({placeholders})
            AND status = 'pending'
            ORDER BY scheduled_for ASC
            """,
            standalone_post_ids,
        )
        
        result = {}
        for row in cur.fetchall():
            post_id = row['standalone_post_id']
            if post_id not in result:
                result[post_id] = {}
            # Store as platform -> scheduled_for dict for easy lookup
            result[post_id][row['platform']] = row['scheduled_for']
        return result


def get_pending_schedule_ids_for_standalone_posts(standalone_post_ids: List[int], db_path: str = DB_PATH) -> dict:
    """Map standalone_post_id -> [ids of its pending scheduled_posts entries].

    The entries themselves, not just when they run, so a caller that deletes a
    saved post can take its queue entries with it: deleting the post alone
    leaves a pending entry pointing at nothing.
    """
    if not standalone_post_ids:
        return {}

    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" for _ in standalone_post_ids)
        cur = conn.execute(
            f"""
            SELECT standalone_post_id, id
            FROM scheduled_posts
            WHERE standalone_post_id IN ({placeholders})
            AND status = 'pending'
            """,
            list(standalone_post_ids),
        )
        result = {}
        for post_id, scheduled_id in cur.fetchall():
            result.setdefault(post_id, []).append(scheduled_id)
        return result


def get_posted_info_for_standalone_posts(standalone_post_ids: List[int], db_path: str = DB_PATH) -> dict:
    """Get posted info for a list of standalone post IDs.
    
    Returns a dict mapping standalone_post_id -> {platform: {url, posted_at}}
    Only includes posts that have been successfully posted.
    """
    if not standalone_post_ids:
        return {}
    
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        placeholders = ",".join("?" for _ in standalone_post_ids)
        cur = conn.execute(
            f"""
            SELECT standalone_post_id, platform, linkedin_post_urn, posted_at
            FROM scheduled_posts
            WHERE standalone_post_id IN ({placeholders})
            AND status = 'posted'
            ORDER BY posted_at DESC
            """,
            standalone_post_ids,
        )
        
        result = {}
        rows = cur.fetchall()
        for row in rows:
            post_id = row['standalone_post_id']
            if post_id not in result:
                result[post_id] = {}
            # Store the most recent posted info per platform
            if row['platform'] not in result[post_id]:
                url = row['linkedin_post_urn']
                if row['platform'] == 'linkedin' and url and not url.startswith('http'):
                    url = f"https://www.linkedin.com/feed/update/{url}"
                result[post_id][row['platform']] = {
                    'url': url,
                    'posted_at': row['posted_at'],
                }
        return result


def list_scheduled_posts(
    status: str | None = None,
    platform: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_order: str = 'asc',
    search: str | None = None,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """List scheduled posts with optional filtering.
    
    Args:
        status: Filter by post status (pending, posted, failed, cancelled)
        platform: Filter by platform (linkedin, threads)
        date_from: Filter posts scheduled on or after this date (YYYY-MM-DD)
        date_to: Filter posts scheduled on or before this date (YYYY-MM-DD)
        sort_order: Sort order for scheduled_for column ('asc' or 'desc')
        search: Words to find in a post's copy or its article's topic; every
            word must appear, in any order, ignoring case (see scheduled_matches_search)
        db_path: Database path
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        query = """
            SELECT sp.*, 
                   soc.content AS social_content, soc.platform AS social_platform,
                   soc.image_url AS social_image_url,
                   a.topic AS article_topic, a.content AS article_content,
                   st.content AS standalone_content, st.platform AS standalone_platform,
                   st.image_url AS standalone_image_url,
                   st.video_url AS standalone_video_url,
                   st.slides AS standalone_slides,
                   st.ig_post_type AS standalone_ig_post_type,
                   st.ig_collaborators AS standalone_ig_collaborators,
                   st.ig_reel_tags AS standalone_ig_reel_tags,
                   st.youtube_state AS standalone_youtube_state
            FROM scheduled_posts sp
            LEFT JOIN social_posts soc ON sp.social_post_id = soc.id
            LEFT JOIN articles a ON sp.article_id = a.id
            LEFT JOIN standalone_posts st ON sp.standalone_post_id = st.id
            WHERE 1=1
        """
        params = []

        if status:
            query += " AND sp.status = ?"
            params.append(status)
        if platform:
            query += " AND sp.platform = ?"
            params.append(platform)
        if date_from:
            query += " AND sp.scheduled_for >= ?"
            params.append(date_from)
        if date_to:
            # Include the entire end date by appending end-of-day time
            query += " AND sp.scheduled_for <= ?"
            params.append(date_to + "T23:59:59")

        # Dynamic sort order (validate to prevent SQL injection)
        order = "DESC" if sort_order.lower() == 'desc' else "ASC"
        # id breaks ties so entries sharing a moment (a post and its copies on
        # other platforms) always list in the same order.
        query += f" ORDER BY sp.scheduled_for {order}, sp.id ASC"
        cur = conn.execute(query, params)
        rows = cur.fetchall()
    terms = (search or '').casefold().split()
    if terms:
        rows = [row for row in rows if scheduled_matches_search(row, terms)]
    return rows


def scheduled_matches_search(row, terms) -> bool:
    """Whether a queue row's copy or article topic holds every one of ``terms``.

    ``terms`` are already case-folded. The comparison is done here and not in SQL
    because SQLite's LIKE and lower() only fold ASCII, so a search for "café"
    would miss "CAFÉ". The queue is a few hundred rows, so the cost is nothing.
    Every entry of a post shares its copy, so a post's platforms match together
    and a search can never leave half of a grouped row behind.
    """
    text = ' '.join(
        _scheduled_field(row, name) or ''
        for name in ('social_content', 'standalone_content', 'article_topic')
    ).casefold()
    return all(term in text for term in terms)


def _scheduled_field(row, name):
    """A column of a queue row, or None when the row does not carry it."""
    return row[name] if name in row.keys() else None


def scheduled_group_key(row):
    """What makes two queue entries one post going to more than one place.

    The queue holds one entry per platform and account, so a post sent to three
    places is three entries. They are the same post when they have the same
    copy, image, slides and video, are in the same state and go out at the same moment;
    that is the key. An article is the same post by its article id, since the
    copy it publishes is built from the article. An entry with nothing to show
    (its post was deleted) is never merged with anything.
    """
    post_type = _scheduled_field(row, 'post_type')
    article_id = _scheduled_field(row, 'article_id')
    if post_type == 'article' and article_id:
        what = ('article', article_id)
    else:
        content = (_scheduled_field(row, 'social_content')
                   or _scheduled_field(row, 'standalone_content') or '')
        if not content:
            return ('entry', row['id'])
        image = (_scheduled_field(row, 'social_image_url')
                 or _scheduled_field(row, 'standalone_image_url') or '')
        what = ('copy', content, image, _scheduled_field(row, 'standalone_video_url') or '',
                _scheduled_field(row, 'standalone_slides') or '')
    return (post_type, what, row['status'], row['scheduled_for'])


def group_scheduled_rows(rows):
    """``rows`` (from list_scheduled_posts) as lists of entries that are one post.

    Groups come out in the order their first entry appears, and entries keep
    their order within a group. A group holds at most one entry per platform
    and account: a second entry for the same account is a deliberate repost,
    so it starts a group of its own rather than hiding in this one.
    """
    groups = []
    open_groups = {}
    for row in rows:
        slot = (_scheduled_field(row, 'platform'), _scheduled_field(row, 'account_id'))
        for group in open_groups.setdefault(scheduled_group_key(row), []):
            if slot not in group['slots']:
                group['slots'].add(slot)
                group['rows'].append(row)
                break
        else:
            group = {'slots': {slot}, 'rows': [row]}
            open_groups[scheduled_group_key(row)].append(group)
            groups.append(group)
    return [group['rows'] for group in groups]


def get_scheduled_group_ids(scheduled_id: int, db_path: str = DB_PATH) -> List[int]:
    """The ids of every queue entry shown in one row with ``scheduled_id``.

    A row that does not exist (or has no copies) is its own group.
    """
    with sqlite3.connect(db_path) as conn:
        found = conn.execute(
            "SELECT status FROM scheduled_posts WHERE id = ?", (scheduled_id,)
        ).fetchone()
    if not found:
        return [scheduled_id]
    for group in group_scheduled_rows(list_scheduled_posts(status=found[0], db_path=db_path)):
        ids = [row['id'] for row in group]
        if scheduled_id in ids:
            return ids
    return [scheduled_id]


def get_pending_scheduled_posts(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Get all pending scheduled posts that are due (scheduled_for <= now).
    
    Uses local time since time slots are configured in local time by users.
    """
    now = datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT sp.*, 
                   soc.content AS social_content, soc.platform AS social_platform,
                   soc.image_url AS social_image_url,
                   a.topic AS article_topic, a.content AS article_content,
                   a.episode_id,
                   st.content AS standalone_content, st.platform AS standalone_platform,
                   st.image_url AS standalone_image_url,
                   st.video_url AS standalone_video_url,
                   st.slides AS standalone_slides,
                   st.ig_post_type AS standalone_ig_post_type,
                   st.ig_collaborators AS standalone_ig_collaborators,
                   st.ig_reel_tags AS standalone_ig_reel_tags,
                   st.youtube_state AS standalone_youtube_state
            FROM scheduled_posts sp
            LEFT JOIN social_posts soc ON sp.social_post_id = soc.id
            LEFT JOIN articles a ON sp.article_id = a.id
            LEFT JOIN standalone_posts st ON sp.standalone_post_id = st.id
            WHERE sp.status = 'pending' AND sp.scheduled_for <= ?
            ORDER BY sp.scheduled_for ASC
            """,
            (now,),
        )
        return cur.fetchall()


def update_scheduled_post_time(
    scheduled_id: int,
    scheduled_for: str,
    db_path: str = DB_PATH,
) -> bool:
    """Update the scheduled time for a pending post.
    
    Returns True if updated successfully, False if post not found or not pending.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE scheduled_posts
            SET scheduled_for = ?
            WHERE id = ? AND status = 'pending'
            """,
            (scheduled_for, scheduled_id),
        )
        conn.commit()
        return cur.rowcount > 0


def redistribute_scheduled_posts(platform: str, db_path: str = DB_PATH,
                                 keep_order: bool = False) -> int:
    """Redistribute all pending posts for a platform to use the earliest available slots.
    
    This should be called when:
    - A time slot is added, deleted, or toggled
    - Daily posting limits are changed
    
    The function clears all existing scheduled times for pending posts of the platform,
    then reassigns them in order using get_next_available_slot(). Planned posts
    (``pinned``) keep their times, and the others are dealt out around them.
    
    Args:
        platform: The platform to redistribute ('linkedin' or 'threads')
        db_path: Database path
        keep_order: Keep the posts in the order they are queued now, instead of
            the order they were created in, so a queue sorted by hand stays sorted.
        
    Returns:
        Number of posts redistributed
    """
    from datetime import datetime
    
    # Get all pending posts for this platform, ordered by their creation time
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"""
            SELECT id FROM scheduled_posts
            WHERE platform = ? AND status = 'pending' AND COALESCE(pinned, 0) = 0
            ORDER BY {'scheduled_for ASC, id' if keep_order else 'created_at'} ASC
            """,
            (platform,),
        )
        pending_posts = [row['id'] for row in cur.fetchall()]
    
    if not pending_posts:
        return 0
    
    # Clear all scheduled times first (set to far future temporarily)
    # This ensures get_next_available_slot doesn't see conflicts
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE scheduled_posts
            SET scheduled_for = '9999-12-31T23:59:59'
            WHERE platform = ? AND status = 'pending' AND COALESCE(pinned, 0) = 0
            """,
            (platform,),
        )
        conn.commit()
    
    # Reassign each post to the next available slot
    redistributed = 0
    for post_id in pending_posts:
        next_slot = get_next_available_slot(platform, db_path)
        if next_slot:
            update_scheduled_post_time(post_id, next_slot, db_path)
            redistributed += 1
        else:
            # No more slots available, leave at far future (will need manual intervention)
            pass
    
    return redistributed


def _assign_group_times(conn, groups, times):
    """Give ``groups[i]`` the moment ``times[i]``, every entry of it at once."""
    for group, when in zip(groups, times):
        ids = [row['id'] for row in group]
        conn.execute(
            f"UPDATE scheduled_posts SET scheduled_for = ? "
            f"WHERE status = 'pending' AND id IN ({','.join('?' for _ in ids)})",
            [when, *ids],
        )


def _movable_groups(db_path: str = DB_PATH):
    """The pending queue as groups, earliest first, without the planned posts,
    whose times are not the queue's to deal out."""
    return [group for group in group_scheduled_rows(list_scheduled_posts(status='pending', db_path=db_path))
            if not any(row['pinned'] for row in group)]


def reorder_scheduled_posts(post_ids: List[int], db_path: str = DB_PATH) -> bool:
    """Reorder pending scheduled posts by swapping their scheduled times.

    Takes a list of post IDs in the desired new order. The scheduled_for times
    are preserved but reassigned based on the new order.

    The queue page shows a post that goes to several platforms as one row, so
    an id stands for its whole group: its copies move with it and keep sharing
    one moment. Times are handed out per group, never per entry, which is what
    keeps a group of three from being split when it swaps places with a lone
    entry. A planned post (``pinned``) keeps its time and takes no part.

    Args:
        post_ids: List of scheduled post IDs in the desired order
        db_path: Database path

    Returns:
        True if successful, False otherwise
    """
    if not post_ids or len(post_ids) < 2:
        return True  # Nothing to reorder

    by_id = {}
    for group in _movable_groups(db_path):
        for row in group:
            by_id[row['id']] = group

    ordered = []
    for post_id in post_ids:
        group = by_id.get(post_id)
        if group is not None and not any(group is seen for seen in ordered):
            ordered.append(group)
    if len(ordered) < 2:
        return True  # Not enough posts to reorder

    # The moments these posts already hold, earliest first; the first post in
    # the new order gets the earliest, and so on.
    times = sorted(group[0]['scheduled_for'] for group in ordered)
    with sqlite3.connect(db_path) as conn:
        _assign_group_times(conn, ordered, times)
        conn.commit()

    return True


def move_posts_to_position(
    post_ids: List[int],
    position: str,
    db_path: str = DB_PATH,
) -> bool:
    """Move selected pending posts to the top or bottom of the queue.

    Moves whole groups (see reorder_scheduled_posts): selecting one entry of a
    post that goes to several platforms moves all of them.

    Args:
        post_ids: List of scheduled post IDs to move
        position: 'top' to move to earliest times, 'bottom' to move to latest times
        db_path: Database path

    Returns:
        True if successful, False otherwise
    """
    if not post_ids:
        return True  # Nothing to move

    # Every pending post, earliest first, as groups; their moments are the
    # slots the new order is dealt into.
    groups = _movable_groups(db_path)
    if len(groups) < 2:
        return True  # Not enough posts to reorder

    selected_ids = set(post_ids)
    selected = [g for g in groups if any(row['id'] in selected_ids for row in g)]
    others = [g for g in groups if not any(row['id'] in selected_ids for row in g)]
    if not selected:
        return True  # No selected posts found

    new_order = selected + others if position == 'top' else others + selected
    times = [group[0]['scheduled_for'] for group in groups]
    with sqlite3.connect(db_path) as conn:
        _assign_group_times(conn, new_order, times)
        conn.commit()

    return True


def update_scheduled_post_status(
    scheduled_id: int,
    status: str,
    linkedin_post_urn: str | None = None,
    error_message: str | None = None,
    platform_post_id: str | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update the status of a scheduled post."""
    with sqlite3.connect(db_path) as conn:
        posted_at = None
        if status == "posted":
            posted_at = datetime.utcnow().isoformat(timespec="seconds")

        conn.execute(
            """
            UPDATE scheduled_posts SET
                status = ?,
                linkedin_post_urn = ?,
                error_message = ?,
                posted_at = ?,
                platform_post_id = ?
            WHERE id = ?
            """,
            (status, linkedin_post_urn, error_message, posted_at, platform_post_id, scheduled_id),
        )
        conn.commit()


def increment_retry_count(scheduled_id: int, db_path: str = DB_PATH) -> int:
    """Increment the retry count for a scheduled post and return the new value."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE scheduled_posts SET retry_count = COALESCE(retry_count, 0) + 1 WHERE id = ?",
            (scheduled_id,),
        )
        conn.commit()
        cur = conn.execute(
            "SELECT retry_count FROM scheduled_posts WHERE id = ?",
            (scheduled_id,),
        )
        row = cur.fetchone()
        return row[0] if row else 0


def cancel_scheduled_post(scheduled_id: int, db_path: str = DB_PATH) -> bool:
    """Cancel a pending scheduled post. Returns True if cancelled."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE scheduled_posts SET status = 'cancelled'
            WHERE id = ? AND status = 'pending'
            """,
            (scheduled_id,),
        )
        conn.commit()
        return cur.rowcount > 0


def cancel_scheduled_post_by_source(
    post_type: str,
    post_id: int,
    platform: str,
    db_path: str = DB_PATH,
) -> bool:
    """Cancel a pending scheduled post by its source post ID and platform.
    
    Args:
        post_type: 'social' or 'standalone'
        post_id: The social_post_id or standalone_post_id
        platform: 'linkedin' or 'threads'
        
    Returns True if a post was cancelled.
    """
    with sqlite3.connect(db_path) as conn:
        if post_type == 'social':
            cur = conn.execute(
                """
                UPDATE scheduled_posts SET status = 'cancelled'
                WHERE social_post_id = ? AND platform = ? AND status = 'pending'
                """,
                (post_id, platform),
            )
        elif post_type == 'standalone':
            cur = conn.execute(
                """
                UPDATE scheduled_posts SET status = 'cancelled'
                WHERE standalone_post_id = ? AND platform = ? AND status = 'pending'
                """,
                (post_id, platform),
            )
        else:
            return False
        conn.commit()
        return cur.rowcount > 0


def delete_scheduled_post(scheduled_id: int, db_path: str = DB_PATH) -> None:
    """Delete a scheduled post."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM scheduled_posts WHERE id = ?", (scheduled_id,))
        conn.commit()


def unqueue_pending(scheduled_id: int, db_path: str = DB_PATH) -> bool:
    """Take a post out of the queue, unless it already went out. False when it did."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM scheduled_posts WHERE id = ? AND status = 'pending'", (scheduled_id,))
        conn.commit()
        return cur.rowcount > 0


def clear_pending_scheduled_posts(db_path: str = DB_PATH) -> int:
    """Clear all pending scheduled posts. Returns the count of deleted posts."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM scheduled_posts WHERE status = 'pending'"
        )
        conn.commit()
        return cur.rowcount


def delete_scheduled_posts_bulk(post_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple scheduled posts by their IDs. Returns count deleted."""
    if not post_ids:
        return 0
    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" for _ in post_ids)
        cur = conn.execute(
            f"DELETE FROM scheduled_posts WHERE id IN ({placeholders})",
            post_ids,
        )
        conn.commit()
        return cur.rowcount


def get_scheduled_posts_for_article(
    article_id: int,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """Get all scheduled posts for a specific article."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT sp.*, soc.content AS social_content
            FROM scheduled_posts sp
            LEFT JOIN social_posts soc ON sp.social_post_id = soc.id
            WHERE sp.article_id = ? OR soc.article_id = ?
            ORDER BY sp.scheduled_for ASC
            """,
            (article_id, article_id),
        )
        return cur.fetchall()


# --- Schedule Time Slots Functions ---


def get_slot_platforms(slot_id: int, db_path: str = DB_PATH) -> List[str]:
    """Get the list of platforms assigned to a time slot.
    
    Returns an empty list if no platforms are explicitly assigned,
    which means the slot applies to ALL platforms.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT platform FROM time_slot_platforms WHERE slot_id = ? ORDER BY platform",
            (slot_id,),
        )
        return [row[0] for row in cur.fetchall()]


def set_slot_platforms(slot_id: int, platforms: List[str], db_path: str = DB_PATH) -> None:
    """Set the platforms for a time slot (replaces any existing assignments).
    
    Pass an empty list to make the slot apply to all platforms.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM time_slot_platforms WHERE slot_id = ?", (slot_id,))
        for platform in platforms:
            conn.execute(
                "INSERT INTO time_slot_platforms (slot_id, platform) VALUES (?, ?)",
                (slot_id, platform),
            )
        conn.commit()


def add_time_slot(
    day_of_week: int,
    time_slot: str,
    enabled: bool = True,
    platforms: List[str] | None = None,
    db_path: str = DB_PATH,
) -> int:
    """Add a new time slot for queue-based scheduling.
    
    Args:
        day_of_week: 0-6 (Monday-Sunday), or -1 for every day
        time_slot: Time in HH:MM format (24-hour)
        enabled: Whether the slot is active
        platforms: List of platform names this slot applies to.
                   None or empty list means all platforms.
    
    Returns:
        The ID of the created time slot
    """
    created_at = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO schedule_time_slots (day_of_week, time_slot, enabled, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (day_of_week, time_slot, 1 if enabled else 0, created_at),
        )
        slot_id = cur.lastrowid
        # Store platform assignments if provided
        if platforms:
            for platform in platforms:
                conn.execute(
                    "INSERT INTO time_slot_platforms (slot_id, platform) VALUES (?, ?)",
                    (slot_id, platform),
                )
        conn.commit()
        return slot_id


def list_time_slots(db_path: str = DB_PATH) -> List[dict]:
    """Get all configured time slots ordered by day and time.
    
    Each returned dict includes a 'platforms' key with the list of
    platform names assigned to the slot (empty list = all platforms).
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM schedule_time_slots
            ORDER BY day_of_week ASC, time_slot ASC
            """
        )
        slots = []
        for row in cur.fetchall():
            slot = dict(row)
            slot['platforms'] = get_slot_platforms(slot['id'], db_path)
            slots.append(slot)
        return slots


def get_enabled_time_slots(platform: str | None = None, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Get only enabled time slots, optionally filtered by platform.
    
    Args:
        platform: If provided, only return slots that are assigned to this
                  platform (or slots with no platform restriction, i.e. all-platform slots).
        db_path: Database path
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if platform:
            # Return slots that either:
            # 1. Have no platform assignments (applies to all), OR
            # 2. Are explicitly assigned to this platform
            cur = conn.execute(
                """
                SELECT s.* FROM schedule_time_slots s
                WHERE s.enabled = 1
                AND (
                    NOT EXISTS (
                        SELECT 1 FROM time_slot_platforms tp WHERE tp.slot_id = s.id
                    )
                    OR EXISTS (
                        SELECT 1 FROM time_slot_platforms tp
                        WHERE tp.slot_id = s.id AND tp.platform = ?
                    )
                )
                ORDER BY s.day_of_week ASC, s.time_slot ASC
                """,
                (platform,),
            )
        else:
            cur = conn.execute(
                """
                SELECT * FROM schedule_time_slots
                WHERE enabled = 1
                ORDER BY day_of_week ASC, time_slot ASC
                """
            )
        return cur.fetchall()


def update_time_slot(
    slot_id: int,
    day_of_week: int | None = None,
    time_slot: str | None = None,
    enabled: bool | None = None,
    platforms: List[str] | None = None,
    db_path: str = DB_PATH,
) -> None:
    """Update a time slot's settings.
    
    Args:
        slot_id: ID of the slot to update
        day_of_week: New day of week (None to leave unchanged)
        time_slot: New time (None to leave unchanged)
        enabled: New enabled state (None to leave unchanged)
        platforms: New platform list (None to leave unchanged;
                   empty list to apply to all platforms)
    """
    with sqlite3.connect(db_path) as conn:
        if day_of_week is not None:
            conn.execute(
                "UPDATE schedule_time_slots SET day_of_week = ? WHERE id = ?",
                (day_of_week, slot_id),
            )
        if time_slot is not None:
            conn.execute(
                "UPDATE schedule_time_slots SET time_slot = ? WHERE id = ?",
                (time_slot, slot_id),
            )
        if enabled is not None:
            conn.execute(
                "UPDATE schedule_time_slots SET enabled = ? WHERE id = ?",
                (1 if enabled else 0, slot_id),
            )
        if platforms is not None:
            conn.execute(
                "DELETE FROM time_slot_platforms WHERE slot_id = ?", (slot_id,)
            )
            for platform in platforms:
                conn.execute(
                    "INSERT INTO time_slot_platforms (slot_id, platform) VALUES (?, ?)",
                    (slot_id, platform),
                )
        conn.commit()


def delete_time_slot(slot_id: int, db_path: str = DB_PATH) -> None:
    """Delete a time slot and its platform assignments."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM time_slot_platforms WHERE slot_id = ?", (slot_id,))
        conn.execute("DELETE FROM schedule_time_slots WHERE id = ?", (slot_id,))
        conn.commit()


def get_next_available_slot(platform: str = "linkedin", db_path: str = DB_PATH) -> str | None:
    """Find the next available time slot for scheduling on a specific platform.
    
    Each platform has its own queue, so a LinkedIn post and a Threads post
    can be scheduled for the same time slot without conflict.
    
    Also respects daily posting limits - if a platform has a max posts per day
    limit set, days that have reached that limit will be skipped.
    
    Args:
        platform: The platform to check slots for (e.g., 'linkedin', 'threads')
        db_path: Database path
    
    Returns the next datetime (ISO format) based on configured time slots
    that doesn't conflict with existing pending posts FOR THE SAME PLATFORM.
    
    Note: Uses LOCAL time for comparison since time slots are configured
    in local time by the user.
    
    Returns:
        ISO format datetime string, or None if no slots configured
    """
    from datetime import datetime, timedelta
    
    slots = get_enabled_time_slots(platform=platform, db_path=db_path)
    if not slots:
        return None
    
    # Get daily limit for this platform (0 = unlimited)
    daily_limit = get_daily_limit(platform, db_path)
    
    # Get existing pending posts for THIS PLATFORM ONLY to check for conflicts
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT scheduled_for FROM scheduled_posts
            WHERE status = 'pending' AND platform = ?
            UNION
            SELECT planned_for FROM planned_posts
            WHERE platform = ? AND status IN ('idea', 'draft')
            """,
            (platform, platform),
        )
        existing_times = {row['scheduled_for'] for row in cur.fetchall()}
    
    # Use local time since time slots are configured in local time
    now = datetime.now()
    
    # Cache for daily post counts to avoid repeated DB queries
    daily_counts_cache = {}
    
    # Look up to 30 days ahead
    for day_offset in range(30):
        check_date = now + timedelta(days=day_offset)
        current_day_of_week = check_date.weekday()  # 0=Monday, 6=Sunday
        date_str = check_date.strftime('%Y-%m-%d')
        
        # Check daily limit if set
        if daily_limit > 0:
            if date_str not in daily_counts_cache:
                daily_counts_cache[date_str] = count_scheduled_posts_for_day(
                    platform, date_str, db_path
                )
            
            # Skip this day if limit reached
            if daily_counts_cache[date_str] >= daily_limit:
                continue
        
        for slot in slots:
            slot_day = slot['day_of_week']
            # -1 means every day
            if slot_day != -1 and slot_day != current_day_of_week:
                continue
            
            # Parse the time slot
            try:
                hour, minute = map(int, slot['time_slot'].split(':'))
            except (ValueError, AttributeError):
                continue
            
            # Create the candidate datetime
            candidate = check_date.replace(
                hour=hour,
                minute=minute,
                second=0,
                microsecond=0,
            )
            
            # Skip if in the past
            if candidate <= now:
                continue
            
            # Check if this slot is already taken for THIS PLATFORM
            candidate_str = candidate.isoformat(timespec="seconds")
            if candidate_str not in existing_times:
                # Update cache to account for this new post if we were to add it
                if daily_limit > 0:
                    daily_counts_cache[date_str] = daily_counts_cache.get(date_str, 0) + 1
                return candidate_str
    
    return None


def initialize_default_time_slots(db_path: str = DB_PATH) -> None:
    """Create default time slots if none exist.
    
    Default slots: 9:00 AM, 12:00 PM, 5:00 PM every day
    """
    existing = list_time_slots(db_path)
    if existing:
        return  # Already have slots configured
    
    default_times = ["09:00", "12:00", "17:00"]
    for time in default_times:
        add_time_slot(
            day_of_week=-1,  # Every day
            time_slot=time,
            enabled=True,
            db_path=db_path,
        )


# =============================================================================
# Platform Daily Limits Functions
# =============================================================================


def get_daily_limit(platform: str, db_path: str = DB_PATH) -> int:
    """Get the max posts per day limit for a platform.
    
    Returns 0 if no limit is set (unlimited).
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT max_posts_per_day FROM platform_daily_limits WHERE platform = ?",
            (platform,),
        )
        row = cur.fetchone()
        return row[0] if row else 0


def set_daily_limit(platform: str, max_posts_per_day: int, db_path: str = DB_PATH) -> None:
    """Set the max posts per day limit for a platform.
    
    Set to 0 for unlimited posts.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO platform_daily_limits (platform, max_posts_per_day)
            VALUES (?, ?)
            ON CONFLICT(platform) DO UPDATE SET max_posts_per_day = excluded.max_posts_per_day
            """,
            (platform, max_posts_per_day),
        )
        conn.commit()


def get_all_daily_limits(db_path: str = DB_PATH) -> dict:
    """Get all platform daily limits as a dictionary.
    
    Returns: {'linkedin': 3, 'threads': 10, ...}
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT platform, max_posts_per_day FROM platform_daily_limits")
        return {row['platform']: row['max_posts_per_day'] for row in cur.fetchall()}


def count_scheduled_posts_for_day(platform: str, date_str: str, db_path: str = DB_PATH) -> int:
    """Count pending scheduled posts for a platform on a specific date, with
    the ones the month plan holds a time for there.
    
    Args:
        platform: The platform (e.g., 'linkedin', 'threads')
        date_str: Date in YYYY-MM-DD format
        
    Returns:
        Number of pending posts scheduled for that day
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            SELECT (SELECT COUNT(*) FROM scheduled_posts
                    WHERE platform = ? AND status = 'pending' AND date(scheduled_for) = ?)
                 + (SELECT COUNT(*) FROM planned_posts
                    WHERE platform = ? AND status IN ('idea', 'draft') AND date(planned_for) = ?)
            """,
            (platform, date_str, platform, date_str),
        )
        return cur.fetchone()[0]


# =============================================================================
# Standalone Posts Functions (Command Center)
# =============================================================================


def add_standalone_post(
    source_type: str,
    source_content: str,
    platform: str,
    content: str,
    image_url: Optional[str] = None,
    repost: bool = False,
    db_path: str = DB_PATH,
    brief_id: Optional[int] = None,
    brief_run_id: Optional[int] = None,
    account_id: Optional[int] = None,
    video_url: Optional[str] = None,
    ig_collaborators: Optional[list] = None,
    ig_reel_tags: Optional[list] = None,
    link_comment: Optional[bool] = None,
) -> int:
    """Save a standalone post (not tied to an article) and return its id.
    
    Args:
        source_type: 'freeform', 'url', or 'text'
        source_content: The original prompt, URL, or text used to generate
        platform: Target platform (e.g., 'linkedin', 'threads', 'twitter')
        content: The generated post content
        image_url: Optional URL of an image to attach to the post
        video_url: Optional URL of a video to attach. A post with a video
            publishes the video and ignores the image.
        ig_collaborators / ig_reel_tags: usernames already cleaned by the caller
            (see instagram_client.normalize_handles); stored as JSON, and only
            meaningful on an Instagram row.
        link_comment: LinkedIn, Threads and X. None follows the account's setting; True
            or False is this post's own choice about sending its link as the
            first comment.
        repost: If True, marks this as an intentional duplicate that bypassed
            the import-time duplicate check so the same content can be posted
            again.
        account_id: Which of the platform's connected accounts this row posts
            as. Left out, it resolves to that platform's default account, so a
            card ticked for "LinkedIn" still lands somewhere concrete while a
            card ticked for a named second LinkedIn keeps its own row.
        
    Returns:
        The ID of the newly created post
    """
    created_at = datetime.utcnow().isoformat(timespec="seconds")
    if account_id is None:
        account_id = resolve_account_id(platform, db_path=db_path)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO standalone_posts (source_type, source_content, platform, content, image_url, created_at, used, repost, brief_id, brief_run_id, account_id, video_url, ig_collaborators, ig_reel_tags, link_comment)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (source_type, source_content, platform, content, image_url, created_at, 1 if repost else 0, brief_id, brief_run_id, account_id, video_url,
             json.dumps(ig_collaborators) if ig_collaborators else None,
             json.dumps(ig_reel_tags) if ig_reel_tags else None,
             None if link_comment is None else (1 if link_comment else 0)),
        )
        conn.commit()
        return cur.lastrowid


def get_existing_standalone_content(db_path: str = DB_PATH) -> dict:
    """Return a dict mapping (platform, content) -> post id for all standalone posts.

    Used by the import route to skip duplicates.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("SELECT id, platform, content FROM standalone_posts")
        result = {}
        for row in cur.fetchall():
            key = (row[1], row[2])
            if key not in result:
                result[key] = row[0]
        return result


def list_standalone_posts(
    source_type: Optional[str] = None,
    platform: Optional[str] = None,
    limit: Optional[int] = None,
    offset: Optional[int] = None,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """List standalone posts, optionally filtered by source type and/or platform.

    Args:
        source_type: Optional filter by source type ('freeform', 'url', 'text')
        platform: Optional filter by platform
        limit: Optional max rows to return (for pagination)
        offset: Optional number of rows to skip (for pagination)

    Returns:
        List of standalone post rows, newest first
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row

        conditions = []
        params = []

        if source_type:
            conditions.append("source_type = ?")
            params.append(source_type)
        if platform:
            conditions.append("platform = ?")
            params.append(platform)

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        limit_clause = ""
        if limit is not None:
            limit_clause = "LIMIT ? OFFSET ?"
            params.append(int(limit))
            params.append(int(offset or 0))

        cur = conn.execute(
            f"""
            SELECT * FROM standalone_posts
            {where_clause}
            ORDER BY created_at DESC
            {limit_clause}
            """,
            params,
        )
        return cur.fetchall()


def get_standalone_post(post_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Retrieve a single standalone post by its id.
    
    Args:
        post_id: The post ID
        
    Returns:
        The post row or None if not found
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM standalone_posts WHERE id = ?",
            (post_id,),
        )
        return cur.fetchone()


def list_standalone_posts_by_source_url(
    url: str,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """List standalone posts generated from a given saved source URL.

    Posts generated from saved sources store the originating URL (truncated to
    1000 chars) in ``source_content`` with a ``source_type`` of ``'saved_source'``
    (Generate from Saved Source), ``'url'`` (the URL tab on the Command Center),
    or ``'agent'`` (the content agent). There is no foreign key, so linkage is by
    URL string.

    Args:
        url: The source URL to match against.

    Returns:
        List of standalone post rows, most recent first.
    """
    if not url:
        return []
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM standalone_posts
            WHERE source_type IN ('saved_source', 'url', 'agent')
              AND source_content = ?
            ORDER BY created_at DESC
            """,
            (url[:1000],),
        )
        return cur.fetchall()


def count_standalone_posts_by_source_urls(
    urls: List[str],
    db_path: str = DB_PATH,
) -> dict:
    """Count standalone posts grouped by their source URL.

    Returns a dict mapping each provided URL (original, untruncated) to the
    number of standalone posts whose ``source_content`` matches it. URLs are
    matched against the stored (truncated to 1000 chars) value.

    Args:
        urls: List of source URLs to count posts for.

    Returns:
        Dict of ``{url: count}`` (URLs with no posts map to 0).
    """
    counts = {u: 0 for u in urls}
    if not urls:
        return counts

    # Map truncated value -> original url(s) so we can report against the
    # caller's original URL strings.
    truncated_to_originals: dict = {}
    for u in urls:
        truncated_to_originals.setdefault(u[:1000], []).append(u)

    truncated_keys = list(truncated_to_originals.keys())
    placeholders = ",".join("?" for _ in truncated_keys)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT source_content, COUNT(*) AS cnt
            FROM standalone_posts
            WHERE source_type IN ('saved_source', 'url', 'agent')
              AND source_content IN ({placeholders})
            GROUP BY source_content
            """,
            truncated_keys,
        )
        for row in cur.fetchall():
            for original in truncated_to_originals.get(row[0], []):
                counts[original] = row[1]
    return counts


def update_standalone_post(
    post_id: int,
    content: str,
    image_url: Optional[str] = None,
    clear_image: bool = False,
    db_path: str = DB_PATH,
) -> None:
    """Update the content and optionally the image of a standalone post.
    
    Args:
        post_id: The post ID
        content: New content for the post
        image_url: Optional new image URL (only updated if provided or clear_image is True)
        clear_image: If True, remove the image (set to NULL)
    """
    with sqlite3.connect(db_path) as conn:
        if clear_image:
            conn.execute(
                f"UPDATE standalone_posts SET content = ?, image_url = NULL, {_DROP_GRAPHIC} WHERE id = ?",
                (content, post_id),
            )
        elif image_url is not None:
            conn.execute(
                f"UPDATE standalone_posts SET content = ?, image_url = ?, {_DROP_GRAPHIC} WHERE id = ?",
                (content, image_url, post_id),
            )
        else:
            conn.execute(
                "UPDATE standalone_posts SET content = ? WHERE id = ?",
                (content, post_id),
            )
        conn.commit()


def update_standalone_post_image(
    post_id: int,
    image_url: Optional[str],
    db_path: str = DB_PATH,
) -> None:
    """Update only the image URL of a standalone post. It replaces a graphic or a carousel.
    
    Args:
        post_id: The post ID
        image_url: New image URL (or None to remove image)
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"UPDATE standalone_posts SET image_url = ?, {_DROP_GRAPHIC} WHERE id = ?",
            (image_url, post_id),
        )
        conn.commit()


# A post's pictures beyond the first. ``slides`` is a carousel, a JSON list of
# {"url", "alt"}, and image_url is its first slide. ``graphic`` is what the picture
# was drawn from (see graphics.py), so it can be changed later.
#
# Both belong to the picture, so setting another one drops them (_DROP_GRAPHIC),
# and an Instagram row that was sending it as a carousel or a Story goes back to a
# single image. A format the owner filled with other media is left alone.
_IG_SENDS_GRAPHIC = ("graphic IS NOT NULL AND ig_post_type IN ('carousel', 'story') "
                     "AND instr(COALESCE(media_items, ''), image_url) > 0")
_DROP_GRAPHIC = (f"ig_post_type = CASE WHEN {_IG_SENDS_GRAPHIC} THEN 'feed' ELSE ig_post_type END, "
                 f"media_items = CASE WHEN {_IG_SENDS_GRAPHIC} THEN NULL ELSE media_items END, "
                 "slides = NULL, graphic = NULL")


def _init_graphics_columns(conn) -> None:
    """Add the columns graphics need. Safe to repeat."""
    for table, names in (("standalone_posts", ("slides", "graphic")), ("planned_posts", ("slides", "graphic")),
                         ("brands", ("designs",))):
        have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name in names:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} TEXT")


def set_post_pictures(post_ids: Iterable[int], pictures: List[dict], graphic: Optional[str] = None,
                      story: bool = False, db_path: str = DB_PATH) -> None:
    """Give saved posts the same finished pictures: one is their image, several a carousel.

    ``post_ids`` are the rows of one card, which must keep matching pictures to stay
    one card. Instagram chooses its format per post, so its rows are set to send
    what was made: a feed image, a carousel or, with ``story``, a Story.
    """
    slides = json.dumps(pictures) if len(pictures) > 1 else None
    kind = "story" if story else "carousel" if slides else "feed"
    items = None if kind == "feed" else json.dumps([{**picture, "kind": "image"} for picture in pictures])
    with sqlite3.connect(db_path) as conn:
        for post_id in post_ids:
            conn.execute("UPDATE standalone_posts SET image_url = ?, slides = ?, graphic = ? WHERE id = ?",
                         (pictures[0]["url"], slides, graphic, post_id))
            conn.execute("UPDATE standalone_posts SET ig_post_type = ?, media_items = ? "
                         "WHERE id = ? AND platform = 'instagram'", (kind, items, post_id))
        conn.commit()


def post_slides(post_id: Optional[int], db_path: str = DB_PATH) -> List[dict]:
    """The slides of a saved post's carousel, or [] for a post with one picture or none."""
    if not post_id:
        return []
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT slides FROM standalone_posts WHERE id = ?", (post_id,)).fetchone()
    slides = _json_or(row[0], []) if row else []
    return slides if isinstance(slides, list) else []


def update_standalone_post_video(
    post_id: int,
    video_url: Optional[str],
    db_path: str = DB_PATH,
) -> None:
    """Set (or with None, clear) the video of a standalone post.

    Args:
        post_id: The post ID
        video_url: Public URL of the video, or None to remove it
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET video_url = ? WHERE id = ?",
            (video_url, post_id),
        )
        conn.commit()


IG_POST_TYPES = ("feed", "carousel", "reel", "story")


def set_standalone_post_media(
    post_id: int,
    ig_post_type: str,
    media_items: Optional[list] = None,
    db_path: str = DB_PATH,
) -> None:
    """Set the Instagram media format and media list for a standalone post.

    Args:
        post_id: The post ID
        ig_post_type: one of 'feed' | 'carousel' | 'reel' | 'story'
        media_items: list of {"url": str, "kind": "image"|"video"} (ignored for feed)

    For 'feed', media_items is cleared and image_url is synced to the first item's
    url when provided (feed stays single-source-of-truth on image_url).
    """
    if ig_post_type not in IG_POST_TYPES:
        raise ValueError(f"Invalid ig_post_type: {ig_post_type!r}")
    items = media_items or []

    with sqlite3.connect(db_path) as conn:
        if ig_post_type == "feed":
            first_url = items[0].get("url") if items else None
            if first_url:
                conn.execute(
                    "UPDATE standalone_posts SET ig_post_type = ?, media_items = NULL, "
                    "image_url = ? WHERE id = ?",
                    ("feed", first_url, post_id),
                )
            else:
                conn.execute(
                    "UPDATE standalone_posts SET ig_post_type = ?, media_items = NULL "
                    "WHERE id = ?",
                    ("feed", post_id),
                )
        else:
            conn.execute(
                "UPDATE standalone_posts SET ig_post_type = ?, media_items = ? WHERE id = ?",
                (ig_post_type, json.dumps(items), post_id),
            )
        conn.commit()


def set_standalone_post_reel_options(
    post_id: int,
    options: Optional[dict],
    db_path: str = DB_PATH,
) -> None:
    """Set the Instagram Reel cover frame and collaborators for a standalone post.

    Args:
        post_id: The post ID
        options: {"thumb_offset_ms": int, "collaborators": [username, ...]};
            None or an empty dict clears them. Only Instagram Reels read it.
    """
    payload = json.dumps(options) if options else None
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET ig_reel_options = ? WHERE id = ?",
            (payload, post_id),
        )
        conn.commit()


def set_standalone_post_user_tags(
    post_id: int,
    user_tags: Optional[list],
    db_path: str = DB_PATH,
) -> None:
    """Set the Instagram people-tags for a standalone post.

    Args:
        post_id: The post ID
        user_tags: list of {"username": str, "x": float, "y": float} with x/y
            in 0..1 image coordinates, or None/[] to clear. Only used when
            publishing feed photos (the Instagram API supports tags there only).
    """
    payload = json.dumps(user_tags) if user_tags else None
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET ig_user_tags = ? WHERE id = ?",
            (payload, post_id),
        )
        conn.commit()


def set_standalone_post_ig_people(
    post_id: int,
    collaborators: Optional[list] = None,
    reel_tags: Optional[list] = None,
    db_path: str = DB_PATH,
) -> None:
    """Set the Instagram collaborators and Reel tags of a standalone post.

    Both are lists of usernames already cleaned by the caller; an empty list or
    None clears that field. They are written together because the compose card
    edits them as one pair, and a field left out would otherwise be ambiguous
    between "unchanged" and "cleared".
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET ig_collaborators = ?, ig_reel_tags = ? WHERE id = ?",
            (json.dumps(collaborators) if collaborators else None,
             json.dumps(reel_tags) if reel_tags else None,
             post_id),
        )
        conn.commit()


def set_standalone_post_link_comment(
    post_id: int,
    enabled: Optional[bool],
    db_path: str = DB_PATH,
) -> None:
    """Set whether a post sends its link as the first comment (or reply).

    ``None`` clears the post's own choice so the account's setting applies
    again; ``True`` and ``False`` are the post's choice and beat the account.
    """
    value = None if enabled is None else (1 if enabled else 0)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET link_comment = ? WHERE id = ?",
            (value, post_id),
        )
        conn.commit()


def set_standalone_post_link_comment_state(
    post_id: int,
    state: Optional[dict],
    db_path: str = DB_PATH,
) -> None:
    """Record what became of a post's first comment, or clear the record.

    ``state`` is a dict with a ``status`` of ``posted`` or ``failed``. A failed
    one carries the comment ``text``, the ``post_urn`` it was meant for and the
    ``error``, which is everything a retry needs without trusting the copy to be
    unchanged since.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET link_comment_state = ? WHERE id = ?",
            (json.dumps(state) if state else None, post_id),
        )
        conn.commit()


def link_comment_state(row) -> Optional[dict]:
    """A post row's first-comment record, or None. Tolerates NULL and bad JSON."""
    raw = row["link_comment_state"] if row is not None and "link_comment_state" in row.keys() else None
    try:
        state = json.loads(raw) if raw else None
    except (ValueError, TypeError):
        return None
    return state if isinstance(state, dict) and state.get("status") else None


def link_in_comment_enabled(post_row, account_row) -> bool:
    """Whether a post sends its link as the first comment (LinkedIn) or reply (Threads, X).

    The post's own choice wins, whichever way it points; a post that has not
    made one follows its account; with neither the link stays in the post, which
    is what every post did before this existed.
    """
    if post_row is not None and "link_comment" in post_row.keys() and post_row["link_comment"] is not None:
        return bool(post_row["link_comment"])
    if account_row is not None and "link_in_comment" in account_row.keys():
        return bool(account_row["link_in_comment"])
    return False


def update_social_post_image(
    post_id: int,
    image_url: Optional[str],
    db_path: str = DB_PATH,
) -> None:
    """Update only the image URL of a social post.

    Args:
        post_id: The post ID
        image_url: New image URL (or None to remove image)
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE social_posts SET image_url = ? WHERE id = ?",
            (image_url, post_id),
        )
        conn.commit()


def delete_standalone_post(post_id: int, db_path: str = DB_PATH) -> None:
    """Delete a standalone post by its id.
    
    Args:
        post_id: The post ID to delete
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM standalone_posts WHERE id = ?", (post_id,))
        conn.commit()


def delete_standalone_posts_bulk(post_ids: List[int], db_path: str = DB_PATH) -> int:
    """Delete multiple standalone posts. Returns count deleted.
    
    Args:
        post_ids: List of post IDs to delete
        
    Returns:
        Number of posts deleted
    """
    if not post_ids:
        return 0
    placeholders = ",".join("?" * len(post_ids))
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"DELETE FROM standalone_posts WHERE id IN ({placeholders})",
            post_ids,
        )
        conn.commit()
        return cur.rowcount


def mark_standalone_post_used(post_id: int, used: bool = True, db_path: str = DB_PATH) -> None:
    """Mark a standalone post as used or unused.
    
    Args:
        post_id: The post ID
        used: True to mark as used, False to mark as unused
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE standalone_posts SET used = ? WHERE id = ?",
            (1 if used else 0, post_id),
        )
        conn.commit()


# =============================================================================
# URL Sources CRUD Functions
# =============================================================================

def add_url_source(
    url: str,
    title: str,
    description: str,
    content: str,
    og_image: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Save extracted URL content for future reuse.
    
    If the URL already exists, updates the existing record.
    
    Args:
        url: The source URL
        title: Page title
        description: Meta description or og:description
        content: Extracted body text content
        og_image: Open Graph image URL (optional)
        
    Returns:
        The id of the inserted or updated record
    """
    created_at = datetime.utcnow().isoformat()
    with sqlite3.connect(db_path) as conn:
        # Check if URL already exists
        cur = conn.execute("SELECT id FROM url_sources WHERE url = ?", (url,))
        existing = cur.fetchone()
        
        if existing:
            # Update existing record
            conn.execute(
                """
                UPDATE url_sources 
                SET title = ?, description = ?, content = ?, og_image = ?, last_used_at = ?
                WHERE id = ?
                """,
                (title, description, content, og_image, created_at, existing[0]),
            )
            conn.commit()
            return existing[0]
        else:
            # Insert new record
            cur = conn.execute(
                """
                INSERT INTO url_sources (url, title, description, content, og_image, created_at, last_used_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (url, title, description, content, og_image, created_at, created_at),
            )
            conn.commit()
            return cur.lastrowid


def list_url_sources(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """List all saved URL sources, ordered by last used date.
    
    Returns:
        List of url_sources rows
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM url_sources
            ORDER BY last_used_at DESC
            """
        )
        return cur.fetchall()


def get_url_source(source_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Get a single URL source by ID.
    
    Args:
        source_id: The source ID
        
    Returns:
        The url_sources row or None if not found
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM url_sources WHERE id = ?",
            (source_id,),
        )
        return cur.fetchone()


def get_url_source_by_url(url: str, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Get a URL source by its URL.
    
    Args:
        url: The source URL
        
    Returns:
        The url_sources row or None if not found
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM url_sources WHERE url = ?",
            (url,),
        )
        return cur.fetchone()


def delete_url_source(source_id: int, db_path: str = DB_PATH) -> bool:
    """Delete a URL source by ID.
    
    Args:
        source_id: The source ID to delete
        
    Returns:
        True if a row was deleted, False otherwise
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM url_sources WHERE id = ?",
            (source_id,),
        )
        conn.commit()
        return cur.rowcount > 0


def update_url_source_last_used(source_id: int, db_path: str = DB_PATH) -> None:
    """Update the last_used_at timestamp for a URL source.
    
    Args:
        source_id: The source ID
    """
    now = datetime.utcnow().isoformat()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE url_sources SET last_used_at = ? WHERE id = ?",
            (now, source_id),
        )
        conn.commit()


def update_url_source_content(
    source_id: int,
    title: str,
    description: str,
    content: str,
    og_image: Optional[str] = None,
    db_path: str = DB_PATH
) -> bool:
    """Update the content of a URL source (for re-extraction).
    
    Args:
        source_id: The source ID to update
        title: New title
        description: New description
        content: New extracted content
        og_image: New OG image URL (optional)
        
    Returns:
        True if updated successfully
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE url_sources 
            SET title = ?, description = ?, content = ?, og_image = ?
            WHERE id = ?
            """,
            (title, description, content, og_image, source_id),
        )
        conn.commit()
        return cur.rowcount > 0


# =============================================================================
# Uploaded Images Library Functions
# =============================================================================


def add_uploaded_image(
    filename: str,
    url: str,
    storage: str,
    size: int = 0,
    media_type: str = 'image',
    db_path: str = DB_PATH,
) -> int:
    """Save an uploaded image or video to the library.

    Args:
        filename: Original or generated filename
        url: The URL to access the media (local path or Cloudinary URL)
        storage: 'local' or 'cloudinary'
        size: File size in bytes
        media_type: 'image' or 'video'

    Returns:
        The id of the inserted record
    """
    created_at = datetime.utcnow().isoformat()
    with sqlite3.connect(db_path) as conn:
        # Check if URL already exists (avoid duplicates)
        cur = conn.execute("SELECT id FROM uploaded_images WHERE url = ?", (url,))
        existing = cur.fetchone()
        if existing:
            return existing[0]

        cur = conn.execute(
            """
            INSERT INTO uploaded_images (filename, url, storage, size, created_at, media_type)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (filename, url, storage, size, created_at, media_type),
        )
        conn.commit()
        return cur.lastrowid


def list_uploaded_images(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """List all uploaded images, ordered by most recent first.
    
    Returns:
        List of uploaded_images rows
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM uploaded_images
            ORDER BY created_at DESC
            """
        )
        return cur.fetchall()


def delete_uploaded_image(image_id: int, db_path: str = DB_PATH) -> bool:
    """Delete an uploaded image record by ID.
    
    Args:
        image_id: The image ID to delete
        
    Returns:
        True if a row was deleted, False otherwise
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM uploaded_images WHERE id = ?",
            (image_id,),
        )
        conn.commit()
        return cur.rowcount > 0


def get_uploaded_image(image_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Get an uploaded image by ID.
    
    Args:
        image_id: The image ID
        
    Returns:
        The uploaded_images row or None if not found
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM uploaded_images WHERE id = ?",
            (image_id,),
        )
        return cur.fetchone()


# =============================================================================
# Recent Prompts Functions
# =============================================================================


def list_recent_prompts(limit: int = 20, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Get unique recent freeform prompts from standalone_posts.
    
    Returns distinct prompts ordered by most recently used, so users can
    easily reuse previous prompts in the Command Center.
    
    Args:
        limit: Maximum number of prompts to return (default 20)
        
    Returns:
        List of rows with 'source_content' and 'created_at' fields
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT source_content, MAX(created_at) as created_at
            FROM standalone_posts
            WHERE source_type = 'freeform'
            AND source_content IS NOT NULL
            AND source_content != ''
            GROUP BY source_content
            ORDER BY MAX(created_at) DESC
            LIMIT ?
            """,
            (limit,),
        )
        return cur.fetchall()


def list_recent_image_prompts(limit: int = 10, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Get recent image generation sessions (prompt + image URL).

    Returns distinct ``(source_content, image_url, created_at)`` combos
    for ``source_type='image'``, ordered by most recently used.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT source_content, image_url, MAX(created_at) as created_at
            FROM standalone_posts
            WHERE source_type = 'image'
            AND image_url IS NOT NULL
            AND image_url != ''
            GROUP BY source_content, image_url
            ORDER BY MAX(created_at) DESC
            LIMIT ?
            """,
            (limit,),
        )
        return cur.fetchall()


def clear_recent_prompts(db_path: str = DB_PATH) -> int:
    """Clear the prompt history by setting source_content to empty for freeform posts.
    
    This preserves the generated posts but removes them from the recent prompts list.
    
    Returns:
        Number of posts affected
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE standalone_posts
            SET source_content = ''
            WHERE source_type = 'freeform'
            AND source_content IS NOT NULL
            AND source_content != ''
            """
        )
        conn.commit()
        return cur.rowcount


def delete_prompt_by_content(prompt_content: str, db_path: str = DB_PATH) -> int:
    """Delete a specific prompt from history by clearing its source_content.
    
    This preserves the generated posts but removes the prompt from the history.
    
    Args:
        prompt_content: The exact prompt text to remove
        
    Returns:
        Number of posts affected
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE standalone_posts
            SET source_content = ''
            WHERE source_type = 'freeform'
            AND source_content = ?
            """,
            (prompt_content,),
        )
        conn.commit()
        return cur.rowcount


def delete_prompts_bulk(prompt_contents: List[str], db_path: str = DB_PATH) -> int:
    """Delete multiple prompts from history by clearing their source_content.
    
    Args:
        prompt_contents: List of prompt texts to remove
        
    Returns:
        Number of posts affected
    """
    if not prompt_contents:
        return 0
    
    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" for _ in prompt_contents)
        cur = conn.execute(
            f"""
            UPDATE standalone_posts
            SET source_content = ''
            WHERE source_type = 'freeform'
            AND source_content IN ({placeholders})
            """,
            prompt_contents,
        )
        conn.commit()
        return cur.rowcount


# =============================================================================
# Prompt Library Functions
# =============================================================================


def add_library_prompt(title: str, content: str, db_path: str = DB_PATH) -> int:
    """Save a named, reusable prompt to the library and return its id."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO prompt_library (title, content, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (title.strip(), content, now, now),
        )
        conn.commit()
        return cur.lastrowid


def list_library_prompts(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return all saved library prompts, most recently updated first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM prompt_library ORDER BY updated_at DESC, id DESC"
        )
        return cur.fetchall()


def get_library_prompt(prompt_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Return a single library prompt by id, or ``None`` if it does not exist."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM prompt_library WHERE id = ?", (prompt_id,)
        )
        return cur.fetchone()


def update_library_prompt(
    prompt_id: int,
    title: str,
    content: str,
    db_path: str = DB_PATH,
) -> int:
    """Update a library prompt's title and content. Returns rows affected."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE prompt_library
            SET title = ?, content = ?, updated_at = ?
            WHERE id = ?
            """,
            (title.strip(), content, now, prompt_id),
        )
        conn.commit()
        return cur.rowcount


def delete_library_prompt(prompt_id: int, db_path: str = DB_PATH) -> int:
    """Delete a library prompt by id. Returns rows affected."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM prompt_library WHERE id = ?", (prompt_id,)
        )
        conn.commit()
        return cur.rowcount


# =============================================================================
# Generated Thumbnails Functions
# =============================================================================


def add_generated_thumbnail(
    youtube_url: str,
    video_id: str | None,
    title: str,
    channel: str,
    aspect: str,
    style: str,
    prompt: str,
    image_relpath: str,
    db_path: str = DB_PATH,
) -> int:
    """Insert a generated thumbnail record and return its ``id``."""
    created_at = datetime.utcnow().isoformat()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO generated_thumbnails
                (youtube_url, video_id, title, channel, aspect, style, prompt, image_relpath, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (youtube_url, video_id, title, channel, aspect, style, prompt, image_relpath, created_at),
        )
        conn.commit()
        return cur.lastrowid


def list_generated_thumbnails(
    limit: int = 50,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """Return saved thumbnails, newest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM generated_thumbnails ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return cur.fetchall()


def get_generated_thumbnail(
    thumbnail_id: int,
    db_path: str = DB_PATH,
) -> Optional[sqlite3.Row]:
    """Return a single generated thumbnail by ``id``, or ``None``."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM generated_thumbnails WHERE id = ?",
            (thumbnail_id,),
        )
        return cur.fetchone()


def delete_generated_thumbnail(
    thumbnail_id: int,
    db_path: str = DB_PATH,
) -> bool:
    """Delete a generated thumbnail row. Returns ``True`` if a row was removed."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM generated_thumbnails WHERE id = ?",
            (thumbnail_id,),
        )
        conn.commit()
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Users (authentication)
# ---------------------------------------------------------------------------


def create_user(
    username: str,
    password_hash: str,
    db_path: str = DB_PATH,
) -> int:
    """Insert a new user and return the new row id.

    Raises ``sqlite3.IntegrityError`` if the username is already taken.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_user_by_username(
    username: str,
    db_path: str = DB_PATH,
) -> Optional[sqlite3.Row]:
    """Return the user row for ``username`` (case-insensitive) or ``None``."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM users WHERE LOWER(username) = LOWER(?)",
            (username,),
        )
        return cur.fetchone()


def get_user_by_id(
    user_id: int,
    db_path: str = DB_PATH,
) -> Optional[sqlite3.Row]:
    """Return the user row for ``user_id`` or ``None``."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        return cur.fetchone()


def count_users(db_path: str = DB_PATH) -> int:
    """Return the total number of registered users."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("SELECT COUNT(*) FROM users")
        return int(cur.fetchone()[0])


def list_users(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return all users ordered by username."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT id, username, created_at, last_login_at FROM users ORDER BY username ASC"
        )
        return cur.fetchall()


def update_last_login(user_id: int, db_path: str = DB_PATH) -> None:
    """Stamp ``last_login_at`` on the given user."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE users SET last_login_at = CURRENT_TIMESTAMP WHERE id = ?",
            (user_id,),
        )
        conn.commit()


# ---------------------------------------------------------------------------
# Activity log
# ---------------------------------------------------------------------------


def log_activity(
    action: str,
    *,
    user_id: Optional[int] = None,
    username: Optional[str] = None,
    method: Optional[str] = None,
    path: Optional[str] = None,
    endpoint: Optional[str] = None,
    target: Optional[str] = None,
    status_code: Optional[int] = None,
    ip: Optional[str] = None,
    user_agent: Optional[str] = None,
    duration_ms: Optional[int] = None,
    details: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Append one row to ``activity_log`` and return its id."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO activity_log (
                user_id, username, action, method, path, endpoint,
                target, status_code, ip, user_agent, duration_ms, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                username,
                action,
                method,
                path,
                endpoint,
                target,
                status_code,
                ip,
                user_agent,
                duration_ms,
                details,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def _activity_filter_clause(
    user_id: Optional[int],
    action: Optional[str],
    start_ts: Optional[str],
    end_ts: Optional[str],
) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)
    if action:
        clauses.append("action LIKE ?")
        params.append(f"%{action}%")
    if start_ts:
        clauses.append("ts >= ?")
        params.append(start_ts)
    if end_ts:
        clauses.append("ts <= ?")
        params.append(end_ts)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def list_activity(
    user_id: Optional[int] = None,
    action: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """Return a page of activity rows matching the filters, newest first."""
    where, params = _activity_filter_clause(user_id, action, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"SELECT * FROM activity_log{where} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            (*params, int(limit), int(offset)),
        )
        return cur.fetchall()


def count_activity(
    user_id: Optional[int] = None,
    action: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Return total number of activity rows matching the filters."""
    where, params = _activity_filter_clause(user_id, action, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(f"SELECT COUNT(*) FROM activity_log{where}", params)
        return int(cur.fetchone()[0])


def iter_activity_for_export(
    user_id: Optional[int] = None,
    action: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> Iterable[sqlite3.Row]:
    """Yield activity rows matching the filters for CSV streaming."""
    where, params = _activity_filter_clause(user_id, action, start_ts, end_ts)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"SELECT * FROM activity_log{where} ORDER BY ts DESC, id DESC",
            params,
        )
        for row in cur:
            yield row
    finally:
        conn.close()


def distinct_activity_actions(db_path: str = DB_PATH) -> List[str]:
    """Return distinct action names in the activity log, alphabetical."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT DISTINCT action FROM activity_log ORDER BY action ASC"
        )
        return [row[0] for row in cur.fetchall() if row[0]]


# ---------------------------------------------------------------------------
# AI usage metering
# ---------------------------------------------------------------------------


def log_usage(
    *,
    mode: str,
    category: str,
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
    audio_seconds: float = 0.0,
    images: int = 0,
    cost_usd: float = 0.0,
    user_id: Optional[int] = None,
    username: Optional[str] = None,
    details: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Append one row to ``usage_events`` and return its id."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO usage_events (
                mode, category, provider, model,
                prompt_tokens, completion_tokens, total_tokens,
                audio_seconds, images, cost_usd,
                user_id, username, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mode,
                category,
                provider,
                model,
                int(prompt_tokens),
                int(completion_tokens),
                int(total_tokens),
                float(audio_seconds),
                int(images),
                float(cost_usd),
                user_id,
                username,
                details,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def _usage_filter_clause(
    mode: Optional[str],
    category: Optional[str],
    start_ts: Optional[str],
    end_ts: Optional[str],
) -> tuple[str, list]:
    clauses: list[str] = []
    params: list = []
    if mode:
        clauses.append("mode = ?")
        params.append(mode)
    if category:
        clauses.append("category = ?")
        params.append(category)
    if start_ts:
        clauses.append("ts >= ?")
        params.append(start_ts)
    if end_ts:
        clauses.append("ts <= ?")
        params.append(end_ts)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return where, params


def usage_totals(
    mode: Optional[str] = None,
    category: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> dict:
    """Return aggregate totals (cost, tokens, counts) for the given filters."""
    where, params = _usage_filter_clause(mode, category, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT
                COUNT(*),
                COALESCE(SUM(cost_usd), 0),
                COALESCE(SUM(total_tokens), 0),
                COALESCE(SUM(prompt_tokens), 0),
                COALESCE(SUM(completion_tokens), 0),
                COALESCE(SUM(audio_seconds), 0),
                COALESCE(SUM(images), 0)
            FROM usage_events{where}
            """,
            params,
        )
        row = cur.fetchone()
        return {
            "events": int(row[0]),
            "cost_usd": float(row[1]),
            "total_tokens": int(row[2]),
            "prompt_tokens": int(row[3]),
            "completion_tokens": int(row[4]),
            "audio_seconds": float(row[5]),
            "images": int(row[6]),
        }


def usage_by_mode(
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> dict:
    """Return ``{mode: {events, cost_usd, total_tokens}}`` for the range."""
    where, params = _usage_filter_clause(None, None, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT mode, COUNT(*), COALESCE(SUM(cost_usd), 0), COALESCE(SUM(total_tokens), 0)
            FROM usage_events{where} GROUP BY mode
            """,
            params,
        )
        return {
            r[0]: {"events": int(r[1]), "cost_usd": float(r[2]), "total_tokens": int(r[3])}
            for r in cur.fetchall()
        }


def usage_by_category(
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> List[dict]:
    """Return per-category cost split into proactive / reactive / total, plus tokens."""
    where, params = _usage_filter_clause(None, None, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT category,
                   COALESCE(SUM(CASE WHEN mode='proactive' THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN mode='reactive'  THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(cost_usd), 0),
                   COALESCE(SUM(total_tokens), 0),
                   COUNT(*)
            FROM usage_events{where}
            GROUP BY category
            ORDER BY 4 DESC
            """,
            params,
        )
        return [
            {
                "category": r[0],
                "proactive_cost": float(r[1]),
                "reactive_cost": float(r[2]),
                "cost_usd": float(r[3]),
                "total_tokens": int(r[4]),
                "events": int(r[5]),
            }
            for r in cur.fetchall()
        ]


def usage_by_model(
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> List[dict]:
    """Return per-model / per-provider cost and token totals, biggest first."""
    where, params = _usage_filter_clause(None, None, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT model, provider, COUNT(*), COALESCE(SUM(cost_usd), 0),
                   COALESCE(SUM(total_tokens), 0)
            FROM usage_events{where}
            GROUP BY model, provider
            ORDER BY 4 DESC
            """,
            params,
        )
        return [
            {
                "model": r[0],
                "provider": r[1],
                "events": int(r[2]),
                "cost_usd": float(r[3]),
                "total_tokens": int(r[4]),
            }
            for r in cur.fetchall()
        ]


def usage_daily(
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> List[dict]:
    """Return per-day cost split into proactive / reactive / total, newest first."""
    where, params = _usage_filter_clause(None, None, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""
            SELECT date(ts) AS day,
                   COALESCE(SUM(CASE WHEN mode='proactive' THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN mode='reactive'  THEN cost_usd ELSE 0 END), 0),
                   COALESCE(SUM(cost_usd), 0),
                   COALESCE(SUM(total_tokens), 0),
                   COUNT(*)
            FROM usage_events{where}
            GROUP BY day
            ORDER BY day DESC
            """,
            params,
        )
        return [
            {
                "day": r[0],
                "proactive_cost": float(r[1]),
                "reactive_cost": float(r[2]),
                "cost_usd": float(r[3]),
                "total_tokens": int(r[4]),
                "events": int(r[5]),
            }
            for r in cur.fetchall()
        ]


def list_usage(
    mode: Optional[str] = None,
    category: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """Return a page of usage-event rows matching the filters, newest first."""
    where, params = _usage_filter_clause(mode, category, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"SELECT * FROM usage_events{where} ORDER BY ts DESC, id DESC LIMIT ? OFFSET ?",
            (*params, int(limit), int(offset)),
        )
        return cur.fetchall()


def count_usage(
    mode: Optional[str] = None,
    category: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> int:
    """Return total number of usage-event rows matching the filters."""
    where, params = _usage_filter_clause(mode, category, start_ts, end_ts)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(f"SELECT COUNT(*) FROM usage_events{where}", params)
        return int(cur.fetchone()[0])


def iter_usage_for_export(
    mode: Optional[str] = None,
    category: Optional[str] = None,
    start_ts: Optional[str] = None,
    end_ts: Optional[str] = None,
    db_path: str = DB_PATH,
) -> Iterable[sqlite3.Row]:
    """Yield usage-event rows matching the filters for CSV streaming."""
    where, params = _usage_filter_clause(mode, category, start_ts, end_ts)
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"SELECT * FROM usage_events{where} ORDER BY ts DESC, id DESC",
            params,
        )
        for row in cur:
            yield row
    finally:
        conn.close()


def distinct_usage_categories(db_path: str = DB_PATH) -> List[str]:
    """Return distinct content categories present in the usage log, alphabetical."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT DISTINCT category FROM usage_events ORDER BY category ASC"
        )
        return [row[0] for row in cur.fetchall() if row[0]]


# --- Content Brief Functions (agentic content preparation) ---

# List-valued columns are stored as JSON strings; callers pass Python lists.
_BRIEF_LIST_FIELDS = ("platforms", "focus_sources", "must_include_keywords", "run_days")

# Columns that update_content_brief is allowed to write (guards the dynamic SQL).
_BRIEF_UPDATABLE = {
    "name", "instructions", "content_type", "platforms", "tone",
    "posts_per_platform", "article_count", "article_style", "focus_sources",
    "must_include_keywords", "audience_persona", "use_web_search",
    "use_saved_sources", "cadence", "run_time", "run_days", "next_run_at",
    "enabled", "auto_queue", "review_window_hours", "max_sources_per_run",
    "max_cost_usd", "max_drafts_per_run", "last_run_at", "last_run_status",
    "user_id", "brand_id",
}


def _encode_brief_value(key: str, value):
    """Serialize a brief field for storage: JSON for list fields, 0/1 for bools."""
    if key in _BRIEF_LIST_FIELDS and isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    if isinstance(value, bool):
        return 1 if value else 0
    return value


def create_content_brief(
    name: str,
    instructions: str,
    content_type: str = "posts",
    platforms=None,
    tone: str = "professional",
    posts_per_platform: int = 3,
    article_count: int = 0,
    article_style: str = "blog",
    focus_sources=None,
    must_include_keywords=None,
    audience_persona: Optional[str] = None,
    use_web_search: bool = True,
    use_saved_sources: bool = True,
    cadence: str = "manual",
    run_time: Optional[str] = None,
    run_days=None,
    next_run_at: Optional[str] = None,
    enabled: bool = True,
    auto_queue: bool = False,
    review_window_hours: int = 24,
    max_sources_per_run: int = 5,
    max_cost_usd: float = 0.5,
    max_drafts_per_run: int = 30,
    user_id: Optional[int] = None,
    brand_id: Optional[int] = None,
    db_path: str = DB_PATH,
) -> int:
    """Create a content brief and return its id.

    List-valued arguments (``platforms``, ``focus_sources``,
    ``must_include_keywords``, ``run_days``) accept Python lists and are stored
    as JSON strings.
    """
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO content_briefs (
                name, instructions, content_type, platforms, tone,
                posts_per_platform, article_count, article_style, focus_sources,
                must_include_keywords, audience_persona, use_web_search,
                use_saved_sources, cadence, run_time, run_days, next_run_at,
                enabled, auto_queue, review_window_hours, max_sources_per_run,
                max_cost_usd, max_drafts_per_run, created_at, updated_at, user_id, brand_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name, instructions, content_type,
                json.dumps(list(platforms or [])), tone,
                posts_per_platform, article_count, article_style,
                json.dumps(list(focus_sources or [])),
                json.dumps(list(must_include_keywords or [])),
                audience_persona, 1 if use_web_search else 0,
                1 if use_saved_sources else 0, cadence, run_time,
                json.dumps(list(run_days or [])), next_run_at,
                1 if enabled else 0, 1 if auto_queue else 0, review_window_hours,
                max_sources_per_run, max_cost_usd, max_drafts_per_run,
                now, now, user_id, brand_id,
            ),
        )
        conn.commit()
        return cur.lastrowid


def update_content_brief(brief_id: int, db_path: str = DB_PATH, **fields) -> None:
    """Update the given columns of a brief. Unknown keys are ignored.

    List-valued fields accept Python lists (JSON-encoded automatically).
    """
    updates = {k: v for k, v in fields.items() if k in _BRIEF_UPDATABLE}
    if not updates:
        return
    cols, params = [], []
    for key, value in updates.items():
        cols.append(f"{key} = ?")
        params.append(_encode_brief_value(key, value))
    cols.append("updated_at = ?")
    params.append(datetime.utcnow().isoformat(timespec="seconds"))
    params.append(brief_id)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"UPDATE content_briefs SET {', '.join(cols)} WHERE id = ?", params
        )
        conn.commit()


def get_content_brief(brief_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Return a single content brief row by id."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM content_briefs WHERE id = ?", (brief_id,))
        return cur.fetchone()


def list_content_briefs(db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return all content briefs, most recently created first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM content_briefs ORDER BY created_at DESC")
        return cur.fetchall()


def delete_content_brief(brief_id: int, db_path: str = DB_PATH) -> None:
    """Delete a brief and all of its run history."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM content_brief_runs WHERE brief_id = ?", (brief_id,))
        conn.execute("DELETE FROM content_briefs WHERE id = ?", (brief_id,))
        conn.commit()


def set_content_brief_enabled(brief_id: int, enabled: bool, db_path: str = DB_PATH) -> None:
    """Enable or disable a brief's recurring schedule."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE content_briefs SET enabled = ?, updated_at = ? WHERE id = ?",
            (1 if enabled else 0, datetime.utcnow().isoformat(timespec="seconds"), brief_id),
        )
        conn.commit()


def set_content_brief_schedule(
    brief_id: int,
    next_run_at: Optional[str] = None,
    last_run_at: Optional[str] = None,
    last_run_status: Optional[str] = None,
    db_path: str = DB_PATH,
) -> None:
    """Update a brief's schedule bookkeeping after a run (or when (re)scheduling).

    ``next_run_at`` is always written (pass ``None`` to clear it, e.g. for a
    paused/manual brief). ``last_run_at``/``last_run_status`` are written only
    when provided.
    """
    sets, params = ["next_run_at = ?"], [next_run_at]
    if last_run_at is not None:
        sets.append("last_run_at = ?")
        params.append(last_run_at)
    if last_run_status is not None:
        sets.append("last_run_status = ?")
        params.append(last_run_status)
    params.append(brief_id)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"UPDATE content_briefs SET {', '.join(sets)} WHERE id = ?", params
        )
        conn.commit()


def get_due_content_briefs(now_iso: str, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return enabled, recurring briefs whose ``next_run_at`` is due (<= now)."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM content_briefs
            WHERE enabled = 1 AND cadence != 'manual'
              AND next_run_at IS NOT NULL AND next_run_at <= ?
            ORDER BY next_run_at ASC
            """,
            (now_iso,),
        )
        return cur.fetchall()


def create_brief_run(brief_id: int, trigger: str = "manual", db_path: str = DB_PATH) -> int:
    """Insert a 'running' run row for a brief and return its id."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO content_brief_runs (brief_id, trigger, status, started_at)
            VALUES (?, ?, 'running', ?)
            """,
            (brief_id, trigger, now),
        )
        conn.commit()
        return cur.lastrowid


def finalize_brief_run(
    run_id: int,
    status: str,
    sources_found: int = 0,
    sources_used: int = 0,
    posts_created: int = 0,
    articles_created: int = 0,
    cost_usd: float = 0.0,
    error_message: Optional[str] = None,
    log=None,
    db_path: str = DB_PATH,
) -> None:
    """Mark a run finished and record its outcome counts. ``log`` may be a list/dict."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    log_str = json.dumps(log) if isinstance(log, (list, dict)) else log
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            UPDATE content_brief_runs
            SET status = ?, finished_at = ?, sources_found = ?, sources_used = ?,
                posts_created = ?, articles_created = ?, cost_usd = ?,
                error_message = ?, log = ?
            WHERE id = ?
            """,
            (
                status, now, sources_found, sources_used, posts_created,
                articles_created, cost_usd, error_message, log_str, run_id,
            ),
        )
        conn.commit()


def get_brief_run(run_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Return a single run row by id."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM content_brief_runs WHERE id = ?", (run_id,))
        return cur.fetchone()


def list_brief_runs(brief_id: int, limit: int = 20, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Return recent runs for a brief, newest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT * FROM content_brief_runs WHERE brief_id = ? ORDER BY started_at DESC LIMIT ?",
            (brief_id, limit),
        )
        return cur.fetchall()


def get_active_brief_run(brief_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Return the brief's currently-running run, if any (concurrency guard)."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT * FROM content_brief_runs
            WHERE brief_id = ? AND status = 'running'
            ORDER BY started_at DESC LIMIT 1
            """,
            (brief_id,),
        )
        return cur.fetchone()


# ── Content Library ─────────────────────────────────────────────────────────

def add_library_root(path: str, label: str = "", role: str = "source",
                     db_path: str = DB_PATH) -> int:
    """Register a folder as a source archive or a taxonomy example folder."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO library_roots (path, label, role, created_at) VALUES (?,?,?,?)",
            (path, label or path.rstrip("/").split("/")[-1], role,
             datetime.now().isoformat(timespec="seconds")),
        )
        cur = conn.execute("SELECT id FROM library_roots WHERE path = ?", (path,))
        row = cur.fetchone()
        return int(row[0]) if row else 0


def list_library_roots(role: Optional[str] = None, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if role:
            cur = conn.execute("SELECT * FROM library_roots WHERE role = ? ORDER BY id", (role,))
        else:
            cur = conn.execute("SELECT * FROM library_roots ORDER BY id")
        return cur.fetchall()


def get_library_root(root_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM library_roots WHERE id = ?", (root_id,))
        return cur.fetchone()


def delete_library_root(root_id: int, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM library_roots WHERE id = ?", (root_id,))


def create_library_scan(root_id: int, db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO library_scans (root_id, status, phase, started_at) VALUES (?,?,?,?)",
            (root_id, "scanning", "walking", datetime.now().isoformat(timespec="seconds")),
        )
        return int(cur.lastrowid)


def update_library_scan(scan_id: int, db_path: str = DB_PATH, **fields) -> None:
    """Patch a scan row.

    A ``stats`` dict is merged into whatever is already stored rather than
    replacing it. Several kinds of job write to the same scan row -- a
    classification pass, then a preview render -- and a wholesale replace meant
    the last one to finish erased the others' results. Passing a JSON string
    still replaces outright, for callers that want a clean slate.
    """
    if not fields:
        return
    allowed = {"status", "phase", "files_total", "events_total", "events_done",
               "bytes_downloaded", "stats", "finished_at", "error_message"}

    if isinstance(fields.get("stats"), dict):
        existing = {}
        with sqlite3.connect(db_path) as conn:
            row = conn.execute("SELECT stats FROM library_scans WHERE id = ?",
                               (scan_id,)).fetchone()
        if row and row[0]:
            try:
                loaded = json.loads(row[0])
                if isinstance(loaded, dict):
                    existing = loaded
            except (TypeError, ValueError):
                existing = {}
        existing.update(fields["stats"])
        fields = {**fields, "stats": json.dumps(existing, default=str)}

    sets, params = [], []
    for key, value in fields.items():
        if key not in allowed:
            continue
        if key == "stats" and not isinstance(value, str):
            value = json.dumps(value, default=str)
        sets.append(f"{key} = ?")
        params.append(value)
    if not sets:
        return
    params.append(scan_id)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE library_scans SET {', '.join(sets)} WHERE id = ?", params)


def get_library_scan(scan_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT s.*, r.path AS root_path, r.label AS root_label
            FROM library_scans s JOIN library_roots r ON r.id = s.root_id
            WHERE s.id = ?
            """,
            (scan_id,),
        )
        return cur.fetchone()


def latest_library_scan(root_id: Optional[int] = None, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        sql = """
            SELECT s.*, r.path AS root_path, r.label AS root_label
            FROM library_scans s JOIN library_roots r ON r.id = s.root_id
        """
        params: list = []
        if root_id:
            sql += " WHERE s.root_id = ?"
            params.append(root_id)
        sql += " ORDER BY s.id DESC LIMIT 1"
        cur = conn.execute(sql, params)
        return cur.fetchone()


def list_library_scans(limit: int = 20, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT s.*, r.path AS root_path, r.label AS root_label
            FROM library_scans s JOIN library_roots r ON r.id = s.root_id
            ORDER BY s.id DESC LIMIT ?
            """,
            (limit,),
        )
        return cur.fetchall()


def bulk_insert_library_files(scan_id: int, rows: Iterable[dict], db_path: str = DB_PATH) -> int:
    """Insert catalogued files in one transaction.

    A scan produces tens of thousands of rows, so this uses executemany rather
    than per-row inserts; the difference is seconds versus minutes.
    """
    payload = [
        (scan_id, r.get("path"), r.get("rel_path"), r.get("name"), r.get("ext"),
         r.get("kind"), r.get("size", 0), r.get("mtime"),
         1 if r.get("materialized") else 0, r.get("captured_at"), r.get("date_source"),
         r.get("year"), r.get("month"), r.get("event_key"), r.get("dup_group", 1),
         r.get("category"), r.get("subcategory"), r.get("confidence", 0),
         r.get("classified_by"), r.get("caption"), r.get("notes"))
        for r in rows
    ]
    if not payload:
        return 0
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO library_files
              (scan_id, path, rel_path, name, ext, kind, size, mtime, materialized,
               captured_at, date_source, year, month, event_key, dup_group,
               category, subcategory, confidence, classified_by, caption, notes)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            payload,
        )
        return len(payload)


def upsert_library_event(scan_id: int, event: dict, db_path: str = DB_PATH) -> None:
    """Record or update one classified event."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO library_events
              (scan_id, event_key, directory, file_count, total_bytes, year,
               date_start, date_end, category, confidence, classified_by, reason,
               captions, transcript)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(scan_id, event_key) DO UPDATE SET
              category = excluded.category,
              confidence = excluded.confidence,
              classified_by = excluded.classified_by,
              reason = excluded.reason,
              captions = excluded.captions,
              transcript = excluded.transcript
            """,
            (scan_id, event.get("event_key"), event.get("directory"),
             event.get("file_count", 0), event.get("total_bytes", 0), event.get("year"),
             event.get("date_start"), event.get("date_end"), event.get("category"),
             event.get("confidence", 0), event.get("classified_by"), event.get("reason"),
             json.dumps(event.get("captions") or []), event.get("transcript")),
        )


def apply_event_labels(scan_id: int, event_key: str, category: str,
                       confidence: float = 0, classified_by: str = "",
                       notes: str = "", db_path: str = DB_PATH) -> int:
    """Propagate an event's label onto every file in it, sparing pinned ones.

    A pinned file carries a correction the owner made by hand. Classification
    revises its own guesses freely on later passes, but overwriting a human
    correction would silently undo review work and make the queue refill with
    labels the owner had already fixed.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE library_files
            SET category = ?, confidence = ?, classified_by = ?, notes = ?
            WHERE scan_id = ? AND event_key = ?
              AND COALESCE(pinned, 0) = 0
            """,
            (category, confidence, classified_by, notes, scan_id, event_key),
        )
        return cur.rowcount


def set_file_caption(file_path: str, scan_id: int, caption: str, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE library_files SET caption = ? WHERE scan_id = ? AND path = ?",
            (caption, scan_id, file_path),
        )


def library_summary(scan_id: int, db_path: str = DB_PATH) -> dict:
    """Aggregate counts for the dashboard: totals, by-year, by-category."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        totals = conn.execute(
            """
            SELECT COUNT(*) AS files, COALESCE(SUM(size),0) AS bytes,
                   COALESCE(SUM(materialized),0) AS local_files,
                   COUNT(DISTINCT event_key) AS events,
                   COUNT(DISTINCT category) AS categories
            FROM library_files WHERE scan_id = ?
            """,
            (scan_id,),
        ).fetchone()

        by_year = conn.execute(
            """
            SELECT year, COUNT(*) AS files, COALESCE(SUM(size),0) AS bytes
            FROM library_files WHERE scan_id = ? GROUP BY year ORDER BY year
            """,
            (scan_id,),
        ).fetchall()

        by_category = conn.execute(
            """
            SELECT COALESCE(NULLIF(category,''),'Unsorted') AS category,
                   COUNT(*) AS files, COALESCE(SUM(size),0) AS bytes,
                   AVG(confidence) AS avg_confidence
            FROM library_files WHERE scan_id = ?
            GROUP BY 1 ORDER BY files DESC
            """,
            (scan_id,),
        ).fetchall()

        by_kind = conn.execute(
            "SELECT kind, COUNT(*) AS files FROM library_files WHERE scan_id = ? GROUP BY kind",
            (scan_id,),
        ).fetchall()

        dupes = conn.execute(
            """
            SELECT COUNT(*) AS files, COALESCE(SUM(size),0) AS bytes
            FROM library_files WHERE scan_id = ? AND dup_group > 1
            """,
            (scan_id,),
        ).fetchone()

        return {
            "totals": dict(totals) if totals else {},
            "by_year": [dict(r) for r in by_year],
            "by_category": [dict(r) for r in by_category],
            "by_kind": {r["kind"]: r["files"] for r in by_kind},
            "duplicates": dict(dupes) if dupes else {},
        }


def query_library_files(
    scan_id: int,
    year: Optional[object] = None,
    category: Optional[str] = None,
    kind: Optional[str] = None,
    search: Optional[str] = None,
    unsorted_only: bool = False,
    duplicates_only: bool = False,
    limit: int = 200,
    offset: int = 0,
    db_path: str = DB_PATH,
) -> tuple[List[sqlite3.Row], int]:
    """Filtered page of catalogued files, plus the total matching count."""
    conditions = ["scan_id = ?"]
    params: list = [scan_id]

    # "none" selects the undated bucket. Testing truthiness here would silently
    # drop the filter for undated files and return the whole catalogue labelled
    # as if it were that bucket.
    if year == "none":
        conditions.append("year IS NULL")
    elif year not in (None, ""):
        conditions.append("year = ?")
        params.append(int(year))
    if category:
        conditions.append("COALESCE(NULLIF(category,''),'Unsorted') = ?")
        params.append(category)
    if kind:
        conditions.append("kind = ?")
        params.append(kind)
    if unsorted_only:
        conditions.append("COALESCE(NULLIF(category,''),'Unsorted') = 'Unsorted'")
    if duplicates_only:
        conditions.append("dup_group > 1")
    if search:
        conditions.append("(rel_path LIKE ? OR caption LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like])

    where = " WHERE " + " AND ".join(conditions)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        total = conn.execute(
            f"SELECT COUNT(*) FROM library_files{where}", params
        ).fetchone()[0]
        rows = conn.execute(
            f"""SELECT * FROM library_files{where}
                ORDER BY year DESC, rel_path LIMIT ? OFFSET ?""",
            params + [int(limit), int(offset)],
        ).fetchall()
        return rows, int(total)


def library_videos(scan_id: int, search: str | None = None, limit: int = 24, db_path: str = DB_PATH) -> tuple[List[sqlite3.Row], int]:
    """Videos worth cutting: the ones already on this computer first, then the newest.

    Under 5 MB they are nearly all the three seconds a phone films around a photo, so
    those only show when somebody searches.
    """
    where, params = "scan_id = ? AND kind = 'video'", [scan_id]
    if search:
        where += " AND (rel_path LIKE ? OR caption LIKE ?)"
        params += [f"%{search}%"] * 2
    else:
        where += " AND size >= 5000000"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        total = conn.execute(f"SELECT COUNT(*) FROM library_files WHERE {where}", params).fetchone()[0]
        rows = conn.execute(f"SELECT * FROM library_files WHERE {where} ORDER BY materialized DESC, captured_at DESC, id DESC LIMIT ?",
                            (*params, int(limit))).fetchall()
    return rows, int(total)


def list_library_events(scan_id: int, category: Optional[str] = None,
                        limit: int = 200, offset: int = 0,
                        db_path: str = DB_PATH) -> List[sqlite3.Row]:
    conditions = ["scan_id = ?"]
    params: list = [scan_id]
    if category:
        conditions.append("COALESCE(NULLIF(category,''),'Unsorted') = ?")
        params.append(category)
    where = " WHERE " + " AND ".join(conditions)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"""SELECT * FROM library_events{where}
                ORDER BY date_start DESC, event_key LIMIT ? OFFSET ?""",
            params + [int(limit), int(offset)],
        )
        return cur.fetchall()


def save_library_categories(categories: Iterable[dict], source: str = "learned",
                            db_path: str = DB_PATH) -> int:
    """Persist the taxonomy, refreshing counts for categories already present."""
    now = datetime.now().isoformat(timespec="seconds")
    count = 0
    with sqlite3.connect(db_path) as conn:
        for cat in categories:
            conn.execute(
                """
                INSERT INTO library_categories
                  (name, subcategories, keywords, example_count, source, active, created_at)
                VALUES (?,?,?,?,?,1,?)
                ON CONFLICT(name) DO UPDATE SET
                  subcategories = excluded.subcategories,
                  keywords = excluded.keywords,
                  example_count = excluded.example_count
                """,
                (cat.get("name"), json.dumps(cat.get("subcategories") or []),
                 json.dumps(cat.get("keywords") or []), cat.get("example_count", 0),
                 source, now),
            )
            count += 1
    return count


def list_library_categories(active_only: bool = True, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        sql = "SELECT * FROM library_categories"
        if active_only:
            sql += " WHERE active = 1"
        sql += " ORDER BY example_count DESC, name"
        return conn.execute(sql).fetchall()


def set_library_category_active(name: str, active: bool, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE library_categories SET active = ? WHERE name = ?",
                     (1 if active else 0, name))


def replace_library_plan(scan_id: int, items: Iterable[dict], db_path: str = DB_PATH) -> int:
    """Discard any existing plan for a scan and store a freshly built one."""
    payload = [
        (scan_id, it.get("file_id"), it.get("dest_rel"), it.get("size", 0),
         it.get("category"), it.get("year"), it.get("confidence", 0),
         1 if it.get("collision") else 0)
        for it in items
    ]
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM library_plan_items WHERE scan_id = ?", (scan_id,))
        if payload:
            conn.executemany(
                """
                INSERT INTO library_plan_items
                  (scan_id, file_id, dest_rel, size, category, year, confidence, collision)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                payload,
            )
    return len(payload)


def library_plan_summary(scan_id: int, db_path: str = DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT state, COUNT(*) AS items, COALESCE(SUM(size),0) AS bytes
            FROM library_plan_items WHERE scan_id = ? GROUP BY state
            """,
            (scan_id,),
        ).fetchall()
        by_cat = conn.execute(
            """
            SELECT category, COUNT(*) AS items, COALESCE(SUM(size),0) AS bytes,
                   SUM(CASE WHEN state='approved' THEN 1 ELSE 0 END) AS approved,
                   SUM(collision) AS collisions
            FROM library_plan_items WHERE scan_id = ?
            GROUP BY category ORDER BY items DESC
            """,
            (scan_id,),
        ).fetchall()
        return {
            "by_state": {r["state"]: {"items": r["items"], "bytes": r["bytes"]} for r in rows},
            "by_category": [dict(r) for r in by_cat],
        }


def set_plan_state(scan_id: int, state: str, categories: Optional[List[str]] = None,
                   item_ids: Optional[List[int]] = None, db_path: str = DB_PATH) -> int:
    """Approve or reject plan items, by category or by explicit id list."""
    conditions = ["scan_id = ?"]
    params: list = [state, scan_id]
    if categories:
        conditions.append(f"category IN ({','.join('?' * len(categories))})")
        params.extend(categories)
    if item_ids:
        conditions.append(f"id IN ({','.join('?' * len(item_ids))})")
        params.extend(int(i) for i in item_ids)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"UPDATE library_plan_items SET state = ? WHERE {' AND '.join(conditions)}",
            params,
        )
        return cur.rowcount


def list_plan_items(scan_id: int, state: Optional[str] = None, limit: int = 500,
                    offset: int = 0, db_path: str = DB_PATH) -> List[sqlite3.Row]:
    conditions = ["p.scan_id = ?"]
    params: list = [scan_id]
    if state:
        conditions.append("p.state = ?")
        params.append(state)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            f"""
            SELECT p.*, f.path AS src_path, f.rel_path AS src_rel, f.kind
            FROM library_plan_items p JOIN library_files f ON f.id = p.file_id
            WHERE {' AND '.join(conditions)}
            ORDER BY p.category, p.year, p.dest_rel
            LIMIT ? OFFSET ?
            """,
            params + [int(limit), int(offset)],
        )
        return cur.fetchall()


def mark_plan_item_applied(item_id: int, error: str = "", db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """UPDATE library_plan_items
               SET state = ?, applied_at = ?, error_message = ? WHERE id = ?""",
            ("failed" if error else "applied",
             datetime.now().isoformat(timespec="seconds"), error or None, item_id),
        )


def get_library_file(file_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """Fetch one catalogued file by id."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM library_files WHERE id = ?", (file_id,))
        return cur.fetchone()


def event_captions(scan_id: int, event_keys: Iterable[str],
                   db_path: str = DB_PATH) -> Dict[str, str]:
    """Map event keys to their first caption.

    Captions are produced once per event and stored there, while the browse
    table lists files. Without this the "what the model saw" column is blank on
    every row even though the description exists.
    """
    keys = [k for k in dict.fromkeys(event_keys) if k]
    if not keys:
        return {}
    out: Dict[str, str] = {}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        # Chunked to stay under SQLite's variable limit on a large page.
        for i in range(0, len(keys), 400):
            chunk = keys[i:i + 400]
            rows = conn.execute(
                f"""SELECT event_key, captions, reason FROM library_events
                    WHERE scan_id = ? AND event_key IN ({','.join('?' * len(chunk))})""",
                [scan_id] + chunk,
            ).fetchall()
            for r in rows:
                text = ""
                try:
                    caps = json.loads(r["captions"] or "[]")
                    text = caps[0] if caps else ""
                except (TypeError, ValueError):
                    text = ""
                out[r["event_key"]] = text or (r["reason"] or "")
    return out


def merge_library_categories(scan_id: int, target: str, sources: Iterable[str],
                             db_path: str = DB_PATH) -> Dict[str, int]:
    """Fold ``sources`` into ``target``, rewriting labels on files and events.

    Consolidating a taxonomy has to move the existing labels with it, or the
    catalogue keeps answering with categories that are no longer offered. The
    source categories are deactivated rather than deleted, so the record of
    what the classifier originally proposed survives.
    """
    srcs = [s for s in sources if s and s != target]
    if not srcs:
        return {"files": 0, "events": 0}
    marks = ",".join("?" * len(srcs))
    with sqlite3.connect(db_path) as conn:
        files = conn.execute(
            f"""UPDATE library_files
                SET previous_category = category, category = ?
                WHERE scan_id = ? AND category IN ({marks})""",
            [target, scan_id] + srcs,
        ).rowcount
        events = conn.execute(
            f"UPDATE library_events SET category = ? WHERE scan_id = ? AND category IN ({marks})",
            [target, scan_id] + srcs,
        ).rowcount
        conn.execute(
            f"UPDATE library_categories SET active = 0 WHERE name IN ({marks})", srcs)
        # The target may be a brand-new umbrella name that has no row yet.
        conn.execute(
            """INSERT INTO library_categories (name, subcategories, keywords,
                   example_count, source, active, created_at)
               VALUES (?,?,?,?,?,1,?)
               ON CONFLICT(name) DO UPDATE SET active = 1""",
            (target, json.dumps([]), json.dumps([]), 0, "merged",
             datetime.now().isoformat(timespec="seconds")),
        )
    return {"files": files, "events": events}


def recount_library_categories(scan_id: int, db_path: str = DB_PATH) -> int:
    """Refresh each category's example count from the catalogue itself."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """SELECT category, COUNT(*) n FROM library_files
               WHERE scan_id = ? AND category IS NOT NULL AND category != ''
               GROUP BY category""",
            (scan_id,),
        ).fetchall()
        for name, n in rows:
            conn.execute("UPDATE library_categories SET example_count = ? WHERE name = ?",
                         (n, name))
        return len(rows)


def move_files_to_event(scan_id: int, file_ids: Iterable[int], event_key: str,
                        db_path: str = DB_PATH) -> int:
    """Reassign files to a different event and clear the label they inherited.

    Used when a folder's video is separated from its stills. The label being
    dropped was derived from a still and never described these files, so it is
    removed rather than carried over -- leaving it would keep a confident wrong
    answer in the catalogue and, worse, make the files look already-classified
    to a resumed pass.
    """
    ids = [int(i) for i in file_ids]
    if not ids:
        return 0
    marks = ",".join("?" * len(ids))
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""UPDATE library_files
                SET event_key = ?, category = NULL, confidence = 0,
                    classified_by = NULL, caption = NULL, notes = NULL
                WHERE scan_id = ? AND id IN ({marks})""",
            [event_key, scan_id] + ids,
        )
        return cur.rowcount


def undo_library_merge(scan_id: int, targets: Optional[List[str]] = None,
                       db_path: str = DB_PATH) -> Dict[str, int]:
    """Restore the labels files carried before a taxonomy merge.

    Only files whose previous label was recorded are touched, and the record is
    cleared as it is consumed so an undo cannot be applied twice. Categories
    that were deactivated by the merge are switched back on, since files are
    about to reference them again.
    """
    conditions = ["scan_id = ?", "previous_category IS NOT NULL", "previous_category != ''"]
    params: list = [scan_id]
    if targets:
        conditions.append(f"category IN ({','.join('?' * len(targets))})")
        params.extend(targets)
    where = " AND ".join(conditions)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        restored_names = [r[0] for r in conn.execute(
            f"SELECT DISTINCT previous_category FROM library_files WHERE {where}", params)]
        files = conn.execute(
            f"""UPDATE library_files
                SET category = previous_category, previous_category = NULL
                WHERE {where}""",
            params,
        ).rowcount
        for name in restored_names:
            conn.execute("UPDATE library_categories SET active = 1 WHERE name = ?", (name,))
    return {"files": files, "categories_restored": len(restored_names),
            "names": sorted(restored_names)}


def merge_undo_available(scan_id: int, db_path: str = DB_PATH) -> Dict[str, int]:
    """How much of the last merge could still be undone."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """SELECT COUNT(*) n, COUNT(DISTINCT previous_category) c
               FROM library_files
               WHERE scan_id = ? AND previous_category IS NOT NULL AND previous_category != ''""",
            (scan_id,),
        ).fetchone()
    return {"files": row[0], "categories": row[1]}


def pin_category(scan_id: int, category: str, event_key: str = "",
                 file_ids: Optional[List[int]] = None,
                 db_path: str = DB_PATH) -> int:
    """Set a category by hand and pin it against future reclassification."""
    conditions = ["scan_id = ?"]
    params: list = [category, scan_id]
    if event_key:
        conditions.append("event_key = ?")
        params.append(event_key)
    if file_ids:
        conditions.append(f"id IN ({','.join('?' * len(file_ids))})")
        params.extend(int(i) for i in file_ids)
    if not event_key and not file_ids:
        return 0
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"""UPDATE library_files
                SET previous_category = COALESCE(previous_category, category),
                    category = ?, confidence = 1.0, classified_by = 'manual',
                    pinned = 1
                WHERE {' AND '.join(conditions)}""",
            params,
        )
        conn.execute(
            """INSERT INTO library_categories (name, subcategories, keywords,
                   example_count, source, active, created_at)
               VALUES (?,?,?,?,?,1,?)
               ON CONFLICT(name) DO UPDATE SET active = 1""",
            (category, json.dumps([]), json.dumps([]), 0, "manual",
             datetime.now().isoformat(timespec="seconds")),
        )
        return cur.rowcount


def unpin_files(scan_id: int, event_key: str = "", db_path: str = DB_PATH) -> int:
    """Release a pin so classification may revise the label again."""
    with sqlite3.connect(db_path) as conn:
        if event_key:
            cur = conn.execute(
                "UPDATE library_files SET pinned = 0 WHERE scan_id = ? AND event_key = ?",
                (scan_id, event_key))
        else:
            cur = conn.execute(
                "UPDATE library_files SET pinned = 0 WHERE scan_id = ?", (scan_id,))
        return cur.rowcount


def pinned_count(scan_id: int, db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM library_files WHERE scan_id = ? AND COALESCE(pinned,0) = 1",
            (scan_id,)).fetchone()[0]


def review_candidates(scan_id: int, limit: int = 200,
                      db_path: str = DB_PATH) -> List[sqlite3.Row]:
    """Events whose label is most likely wrong, worst first.

    Ranking is deliberately cheap and explainable rather than another model
    call: low confidence, a large blast radius, and whether the stored caption
    even exists. The caller refines this with a token-level check of the caption
    against the assigned category, which is what actually catches a confident
    label the evidence contradicts.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            """
            SELECT e.event_key, e.category, e.confidence, e.file_count, e.year,
                   e.captions, e.reason, e.classified_by, e.directory,
                   (SELECT COUNT(*) FROM library_files f
                     WHERE f.scan_id = e.scan_id AND f.event_key = e.event_key
                       AND COALESCE(f.pinned,0) = 1) AS pinned_files
            FROM library_events e
            WHERE e.scan_id = ?
              AND e.category IS NOT NULL AND e.category NOT IN ('', 'Unsorted')
            ORDER BY e.confidence ASC, e.file_count DESC
            LIMIT ?
            """,
            (scan_id, int(limit)),
        ).fetchall()


def insert_new_library_files(scan_id: int, rows: Iterable[dict], db_path: str = DB_PATH) -> List[int]:
    """Insert only files not already catalogued for this scan; return new ids.

    The incremental counterpart of :func:`bulk_insert_library_files`. A sync
    that runs on a schedule re-walks the whole archive every time, and almost
    everything it sees is already known; inserting with IGNORE against the
    (scan_id, path) index keeps the catalogue append-only and lets the caller
    act on just the files that are genuinely new.
    """
    payload = [
        (scan_id, r.get("path"), r.get("rel_path"), r.get("name"), r.get("ext"),
         r.get("kind"), r.get("size", 0), r.get("mtime"),
         1 if r.get("materialized") else 0, r.get("captured_at"), r.get("date_source"),
         r.get("year"), r.get("month"), r.get("event_key"), r.get("dup_group", 1))
        for r in rows
    ]
    if not payload:
        return []
    new_ids: List[int] = []
    with sqlite3.connect(db_path) as conn:
        for row in payload:
            cur = conn.execute(
                """INSERT OR IGNORE INTO library_files
                     (scan_id, path, rel_path, name, ext, kind, size, mtime, materialized,
                      captured_at, date_source, year, month, event_key, dup_group)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                row,
            )
            if cur.rowcount:
                new_ids.append(int(cur.lastrowid))
    return new_ids


def known_library_paths(scan_id: int, db_path: str = DB_PATH) -> set:
    """Every path already in the catalogue for a scan, for cheap membership tests."""
    with sqlite3.connect(db_path) as conn:
        return {r[0] for r in conn.execute(
            "SELECT path FROM library_files WHERE scan_id = ?", (scan_id,))}


def event_keys_in_use(scan_id: int, db_path: str = DB_PATH) -> set:
    with sqlite3.connect(db_path) as conn:
        return {r[0] for r in conn.execute(
            "SELECT DISTINCT event_key FROM library_files WHERE scan_id = ?", (scan_id,))}


# ---------------------------------------------------------------------------
# Connected accounts
#
# One row per login. Everything that publishes names an account, so a platform
# can hold several logins and a single piece of copy can be aimed at any mix of
# them across any mix of platforms.
# ---------------------------------------------------------------------------


def list_social_accounts(
    platform: str | None = None,
    include_removed: bool = False,
    db_path: str = DB_PATH,
) -> List[sqlite3.Row]:
    """Connected accounts, defaults first, then oldest first within a platform."""
    sql = "SELECT * FROM social_accounts"
    clauses, params = [], []
    if platform:
        clauses.append("platform = ?")
        params.append(platform)
    if not include_removed:
        clauses.append("status != 'removed'")
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY platform, is_default DESC, id"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(sql, params).fetchall()


def get_social_account(account_id: int, db_path: str = DB_PATH) -> Optional[sqlite3.Row]:
    """One account by id, or None."""
    if not account_id:
        return None
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            "SELECT * FROM social_accounts WHERE id = ?", (account_id,)
        ).fetchone()


def find_social_account(
    platform: str, external_id: str, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The account for a platform's own id, or None if it was never connected."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            "SELECT * FROM social_accounts WHERE platform = ? AND external_id = ?",
            (platform, str(external_id)),
        ).fetchone()


def get_default_social_account(
    platform: str, db_path: str = DB_PATH
) -> Optional[sqlite3.Row]:
    """The account a bare platform name means, or None if none are connected."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return conn.execute(
            "SELECT * FROM social_accounts WHERE platform = ? AND status != 'removed' "
            "ORDER BY is_default DESC, id LIMIT 1",
            (platform,),
        ).fetchone()


def upsert_social_account(
    platform: str,
    external_id: str,
    display_name: str | None = None,
    handle: str | None = None,
    avatar_url: str | None = None,
    label: str | None = None,
    db_path: str = DB_PATH,
) -> int:
    """Record a connected login, returning its account id.

    Called from every OAuth callback. Re-authorising an account already
    connected refreshes it in place; authorising a different one adds a second
    account rather than replacing the first, which is the whole point.
    """
    with sqlite3.connect(db_path) as conn:
        account_id = _upsert_account_row(
            conn,
            platform=platform,
            external_id=str(external_id),
            display_name=display_name,
            handle=handle,
            avatar_url=avatar_url,
            label=label,
        )
        conn.commit()
        return account_id


def set_default_social_account(account_id: int, db_path: str = DB_PATH) -> bool:
    """Make one account the platform default. False if the id is unknown."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT platform FROM social_accounts WHERE id = ?", (account_id,)
        ).fetchone()
        if not row:
            return False
        conn.execute(
            "UPDATE social_accounts SET is_default = 0 WHERE platform = ?", (row[0],)
        )
        conn.execute(
            "UPDATE social_accounts SET is_default = 1, updated_at = ? WHERE id = ?",
            (datetime.utcnow().isoformat(timespec="seconds"), account_id),
        )
        conn.commit()
        return True


def set_social_account_label(
    account_id: int, label: str | None, db_path: str = DB_PATH
) -> bool:
    """Name an account ("Work", "Brand"). Blank clears back to the profile name."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE social_accounts SET label = ?, updated_at = ? WHERE id = ?",
            ((label or "").strip() or None,
             datetime.utcnow().isoformat(timespec="seconds"), account_id),
        )
        conn.commit()
        return cur.rowcount > 0


def set_social_account_link_in_comment(
    account_id: int, enabled: bool, db_path: str = DB_PATH
) -> bool:
    """Make an account send its posts' links as first comments (or stop).

    False if the id is unknown. Whether the platform can do it is the caller's
    question: the column exists on every account but only LinkedIn, Threads and
    X read it.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE social_accounts SET link_in_comment = ?, updated_at = ? WHERE id = ?",
            (1 if enabled else 0,
             datetime.utcnow().isoformat(timespec="seconds"), account_id),
        )
        conn.commit()
        return cur.rowcount > 0


def set_social_account_link_reply_blocked(
    account_id: int, note: Optional[dict], db_path: str = DB_PATH
) -> bool:
    """Record that the platform refused an account's link comments, or clear it.

    ``note`` is ``{"error", "at"}``; None clears it. While it is set the
    publisher keeps that account's links in the post (see
    ``social_publisher``). False if the id is unknown.
    """
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE social_accounts SET link_reply_blocked = ? WHERE id = ?",
            (json.dumps(note) if note else None, account_id),
        )
        conn.commit()
        return cur.rowcount > 0


def link_reply_blocked(account_row) -> Optional[dict]:
    """An account's refused-link-comment note, or None. Tolerates NULL and bad JSON."""
    raw = (account_row["link_reply_blocked"]
           if account_row is not None and "link_reply_blocked" in account_row.keys() else None)
    try:
        note = json.loads(raw) if raw else None
    except (ValueError, TypeError):
        return None
    return note if isinstance(note, dict) else None


def set_social_account_status(
    account_id: int, status: str, db_path: str = DB_PATH
) -> bool:
    """Flag an account 'active' or 'expired' so the UI can show it needs a reconnect."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE social_accounts SET status = ?, updated_at = ? WHERE id = ?",
            (status, datetime.utcnow().isoformat(timespec="seconds"), account_id),
        )
        conn.commit()
        return cur.rowcount > 0


def delete_social_account(account_id: int, db_path: str = DB_PATH) -> bool:
    """Disconnect one account: drop its token and hand the default on.

    Only this account's token goes; the platform's other logins keep working.
    Posts and queue entries that named it fall back to NULL, which resolves to
    whichever account is default when they publish, so nothing is orphaned.
    """
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT platform, is_default FROM social_accounts WHERE id = ?",
            (account_id,),
        ).fetchone()
        if not row:
            return False
        platform, was_default = row[0], row[1]
        ident = _TOKEN_IDENTITY.get(platform)
        if ident:
            conn.execute(
                f"DELETE FROM {ident['table']} WHERE account_id = ?", (account_id,)
            )
        for table in ("standalone_posts", "social_posts", "scheduled_posts"):
            conn.execute(
                f"UPDATE {table} SET account_id = NULL WHERE account_id = ?",
                (account_id,),
            )
        # An idea was planned for this account and no other, so it goes too.
        conn.execute("DELETE FROM planned_posts WHERE account_id = ? AND status != 'approved'", (account_id,))
        conn.execute("DELETE FROM social_accounts WHERE id = ?", (account_id,))
        if was_default:
            heir = _default_account_id(conn, platform)
            if heir:
                conn.execute(
                    "UPDATE social_accounts SET is_default = 1 WHERE id = ?", (heir,)
                )
        conn.commit()
        return True


def resolve_account_id(
    platform: str, account_id: int | None = None, db_path: str = DB_PATH
) -> Optional[int]:
    """The account a publish should use, given an explicit id or none.

    An id that belongs to another platform (a stale pick from the browser) is
    refused rather than quietly redirected, because posting a card to the wrong
    account is worse than not posting it.
    """
    if account_id:
        account = get_social_account(int(account_id), db_path=db_path)
        if not account or account["platform"] != platform:
            return None
        return account["id"]
    default = get_default_social_account(platform, db_path=db_path)
    return default["id"] if default else None


def first_run_counts(db_path: str = DB_PATH) -> dict:
    """What a new owner has done so far, for Compose's getting-started checklist.

    Read from the tables that already hold the answer, so the checklist never
    disagrees with the app: connected accounts, saved posts, anything ever
    queued (pending or not), and anything that went out.
    """
    with sqlite3.connect(db_path) as conn:
        one = lambda sql: conn.execute(sql).fetchone()[0]
        return {
            "accounts": one("SELECT COUNT(*) FROM social_accounts WHERE status != 'removed'"),
            "posts": one("SELECT COUNT(*) FROM standalone_posts"),
            "queued": one("SELECT COUNT(*) FROM scheduled_posts"),
            "posted": one("SELECT COUNT(*) FROM scheduled_posts WHERE status = 'posted'"),
        }


def count_social_accounts(platform: str | None = None, db_path: str = DB_PATH) -> int:
    """How many accounts are connected, for a platform or in total."""
    with sqlite3.connect(db_path) as conn:
        if platform:
            cur = conn.execute(
                "SELECT COUNT(*) FROM social_accounts "
                "WHERE platform = ? AND status != 'removed'",
                (platform,),
            )
        else:
            cur = conn.execute(
                "SELECT COUNT(*) FROM social_accounts WHERE status != 'removed'"
            )
        return cur.fetchone()[0]


# ── Outreach ────────────────────────────────────────────────────────────────
#
# Leads for the owner's program and the conversations held with them. The
# outreach worker reads inbound messages and writes drafts; only the Send route
# (outreach_sender) ever moves a draft out of the building. Times in these tables
# are UTC, written as "YYYY-MM-DD HH:MM:SS" like usage_events.ts, so they compare
# as strings.

# Statuses that make a message the lead's one "open" item on a channel. The
# partial unique index below allows at most one of these per lead and channel,
# which is what stops a second draft (or a second send) from appearing beside
# the first.
OUTREACH_OPEN_STATUSES = ("draft", "sending", "needs_review")

# Outbound statuses that mean "this may have reached the person". They count
# toward the per-lead frequency cap and mark the lead as already contacted.
OUTREACH_REACHED_STATUSES = ("sending", "sent", "delivered", "unknown", "external", "logged")

LEAD_STAGES = ("new", "contacted", "replied", "booked", "enrolled", "not_fit")

# Every business detail starts empty: the owner fills in "Your business
# context" in Setup, and the agent drafts nothing until they have.
OUTREACH_PROFILE_DEFAULTS = {
    "business_name": "",
    "business_field": "",
    "program_summary": "",
    "ideal_lead": "",
    "offers": [],
    "voice_notes": "",
    "sms_signature": "",
    "send_window_start": "08:00",
    "send_window_end": "20:00",
    "timezone": "America/New_York",
    "daily_draft_cap": 25,
    "daily_send_cap": 50,
    "daily_cost_cap": 1.0,
    "follow_up_days": 3,
    "max_follow_ups": 2,
    # Threads keyword search: what people looking for the owner's offer would write.
    "search_keywords": [],
    "search_daily_queries": 40,
    # The consent a Kartra webhook opt-in arrives with, attested once in Setup.
    "webhook_consent": {},
}

_OUTREACH_PROFILE_JSON = ("offers", "search_keywords", "webhook_consent", "runtime_state",
                          "last_run_summary")
_OUTREACH_PROFILE_UPDATABLE = set(OUTREACH_PROFILE_DEFAULTS) | {
    "sms_paused_reason", "last_run_at", "last_run_summary", "last_poll_error",
    "runtime_state", "starter_brief_id",
}

# Columns added after the outreach tables first shipped: (name, SQL type and default).
_OUTREACH_PROFILE_LATER = (
    ("business_name", "TEXT"),
    ("business_field", "TEXT"),
    ("search_keywords", "TEXT"),
    ("search_daily_queries", "INTEGER DEFAULT 40"),
    ("webhook_consent", "TEXT"),
    ("runtime_state", "TEXT"),
    ("starter_brief_id", "INTEGER"),
)

_LEAD_JSON = ("magnets", "tags")
_LEAD_UPDATABLE = {
    "name", "email", "phone", "source", "kartra_id", "sms_consent", "call_consent",
    "consent_source", "consent_at", "opted_out_at", "opt_out_source", "do_not_contact",
    "magnets", "tags", "quiz_result", "stage", "score", "notes", "timezone",
    "last_contact_at", "last_inbound_at", "next_follow_up_at", "follow_ups_sent",
    "call_brief", "call_brief_at", "import_batch_id", "opted_in_at",
}

_MESSAGE_UPDATABLE = {
    "lead_id", "body", "context", "status", "external_id", "peer", "error",
    "attempts", "sent_by", "sent_at", "kind", "based_on_message_id",
}


def outreach_now() -> str:
    """The current UTC time in the outreach tables' format."""
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def _init_outreach_tables(conn) -> None:
    """Create the outreach tables. Called from init_db; safe to run repeatedly."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS outreach_profile (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            program_summary TEXT,
            ideal_lead TEXT,
            offers TEXT,
            voice_notes TEXT,
            sms_signature TEXT,
            send_window_start TEXT DEFAULT '08:00',
            send_window_end TEXT DEFAULT '20:00',
            timezone TEXT DEFAULT 'America/New_York',
            daily_draft_cap INTEGER DEFAULT 25,
            daily_send_cap INTEGER DEFAULT 50,
            daily_cost_cap REAL DEFAULT 1.0,
            follow_up_days INTEGER DEFAULT 3,
            max_follow_ups INTEGER DEFAULT 2,
            sms_paused_reason TEXT,
            last_run_at TEXT,
            last_run_summary TEXT,
            last_poll_error TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lead_import_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            form_name TEXT,
            consent_types TEXT,
            consent_wording TEXT,
            consent_date TEXT,
            covers_texts INTEGER DEFAULT 0,
            rows_total INTEGER DEFAULT 0,
            rows_added INTEGER DEFAULT 0,
            rows_updated INTEGER DEFAULT 0,
            rows_rejected INTEGER DEFAULT 0,
            user_id INTEGER,
            created_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT,
            phone TEXT,
            source TEXT,
            kartra_id TEXT,
            sms_consent INTEGER DEFAULT 0,
            call_consent INTEGER DEFAULT 0,
            consent_source TEXT,
            consent_at TEXT,
            opted_in_at TEXT,
            opted_out_at TEXT,
            opt_out_source TEXT,
            do_not_contact INTEGER DEFAULT 0,
            magnets TEXT,
            tags TEXT,
            quiz_result TEXT,
            stage TEXT DEFAULT 'new',
            score INTEGER DEFAULT 0,
            notes TEXT,
            timezone TEXT,
            last_contact_at TEXT,
            last_inbound_at TEXT,
            next_follow_up_at TEXT,
            follow_ups_sent INTEGER DEFAULT 0,
            call_brief TEXT,
            call_brief_at TEXT,
            import_batch_id INTEGER,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS lead_identities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_id INTEGER NOT NULL,
            kind TEXT NOT NULL,
            value TEXT NOT NULL,
            created_at TEXT,
            FOREIGN KEY(lead_id) REFERENCES leads(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS outreach_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_id INTEGER,
            channel TEXT NOT NULL,
            direction TEXT NOT NULL,
            kind TEXT,
            body TEXT,
            context TEXT,
            based_on_message_id INTEGER,
            status TEXT NOT NULL,
            external_id TEXT,
            peer TEXT,
            error TEXT,
            attempts INTEGER DEFAULT 0,
            sent_by INTEGER,
            created_at TEXT,
            updated_at TEXT,
            sent_at TEXT,
            FOREIGN KEY(lead_id) REFERENCES leads(id) ON DELETE CASCADE
        )
        """
    )
    cols = {row[1] for row in conn.execute("PRAGMA table_info(outreach_profile)")}
    for name, sql_type in _OUTREACH_PROFILE_LATER:
        if name not in cols:
            conn.execute(f"ALTER TABLE outreach_profile ADD COLUMN {name} {sql_type}")
    # The owner's recent posts the listener has looked at, and how many comments
    # they had then, so a post with nothing new is not fetched again.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS outreach_watch (
            platform TEXT NOT NULL,
            account_id INTEGER NOT NULL,
            post_id TEXT NOT NULL,
            seen_count INTEGER DEFAULT -1,
            checked_at TEXT,
            PRIMARY KEY (platform, account_id, post_id)
        )
        """
    )
    open_list = ", ".join(f"'{s}'" for s in OUTREACH_OPEN_STATUSES)
    for stmt in (
        # One identity (an email, a phone number, a handle) belongs to one lead.
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_lead_identities_value "
        "ON lead_identities(kind, value)",
        "CREATE INDEX IF NOT EXISTS idx_lead_identities_lead ON lead_identities(lead_id)",
        "CREATE INDEX IF NOT EXISTS idx_leads_stage ON leads(stage, score DESC)",
        # A platform's message id is seen once, however many times it is polled.
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_outreach_messages_external "
        "ON outreach_messages(channel, external_id) WHERE external_id IS NOT NULL",
        # At most one open item (draft, being sent, or awaiting review) per lead
        # and channel.
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_outreach_messages_open "
        f"ON outreach_messages(lead_id, channel) WHERE status IN ({open_list}) "
        "AND lead_id IS NOT NULL",
        "CREATE INDEX IF NOT EXISTS idx_outreach_messages_lead "
        "ON outreach_messages(lead_id, channel, created_at)",
        "CREATE INDEX IF NOT EXISTS idx_outreach_messages_status "
        "ON outreach_messages(status, updated_at)",
    ):
        conn.execute(stmt)


def _json_or(value, default):
    if value is None or value == "":
        return default
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return default


# --- Outreach profile ---

def get_outreach_profile(db_path: str = DB_PATH) -> dict:
    """The single outreach profile row, created with the defaults on first read."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM outreach_profile WHERE id = 1").fetchone()
        if row is None:
            fields = dict(OUTREACH_PROFILE_DEFAULTS)
            for key in ("offers", "search_keywords", "webhook_consent"):
                fields[key] = json.dumps(fields[key])
            cols = ", ".join(fields)
            marks = ", ".join("?" for _ in fields)
            conn.execute(
                f"INSERT OR IGNORE INTO outreach_profile (id, {cols}, updated_at) "
                f"VALUES (1, {marks}, ?)",
                (*fields.values(), outreach_now()),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM outreach_profile WHERE id = 1").fetchone()
    profile = dict(row)
    profile["offers"] = _json_or(profile.get("offers"), [])
    profile["last_run_summary"] = _json_or(profile.get("last_run_summary"), {})
    keywords = profile.get("search_keywords")
    profile["search_keywords"] = _json_or(keywords, []) if keywords is not None \
        else list(OUTREACH_PROFILE_DEFAULTS["search_keywords"])
    if profile.get("search_daily_queries") is None:
        profile["search_daily_queries"] = OUTREACH_PROFILE_DEFAULTS["search_daily_queries"]
    profile["webhook_consent"] = _json_or(profile.get("webhook_consent"), {})
    profile["runtime_state"] = _json_or(profile.get("runtime_state"), {})
    for key in ("business_name", "business_field", "program_summary", "ideal_lead",
                "voice_notes", "sms_signature"):
        profile[key] = profile.get(key) or ""
    return profile


def update_outreach_runtime(db_path: str = DB_PATH, **changes) -> dict:
    """Merge ``changes`` into the profile's runtime state (sources, search budget, cursors)."""
    state = get_outreach_profile(db_path=db_path)["runtime_state"]
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(state.get(key), dict):
            state[key] = {**state[key], **value}
        else:
            state[key] = value
    update_outreach_profile(db_path=db_path, runtime_state=state)
    return state


def update_outreach_profile(db_path: str = DB_PATH, **fields) -> None:
    """Write the given profile columns. Unknown keys are ignored."""
    get_outreach_profile(db_path=db_path)  # make sure the row exists
    sets, params = [], []
    for key, value in fields.items():
        if key not in _OUTREACH_PROFILE_UPDATABLE:
            continue
        if key in _OUTREACH_PROFILE_JSON:
            value = json.dumps(value) if not isinstance(value, str) else value
        sets.append(f"{key} = ?")
        params.append(value)
    if not sets:
        return
    sets.append("updated_at = ?")
    params.append(outreach_now())
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE outreach_profile SET {', '.join(sets)} WHERE id = 1", params)
        conn.commit()


# --- Leads ---

def _lead_dict(row) -> dict | None:
    if row is None:
        return None
    lead = dict(row)
    for key in _LEAD_JSON:
        lead[key] = _json_or(lead.get(key), [])
    return lead


def _encode_lead_fields(fields: dict) -> dict:
    out = {}
    for key, value in fields.items():
        if key not in _LEAD_UPDATABLE:
            continue
        if key in _LEAD_JSON and isinstance(value, (list, tuple)):
            value = json.dumps(list(value))
        elif isinstance(value, bool):
            value = 1 if value else 0
        out[key] = value
    return out


def create_lead(identities=(), db_path: str = DB_PATH, **fields) -> int:
    """Create a lead and claim its identities; returns the new id.

    ``identities`` is a list of ``(kind, value)`` pairs. An identity another lead
    already holds raises ``sqlite3.IntegrityError`` and nothing is written, so a
    caller that has not looked the person up first cannot make a duplicate.
    """
    now = outreach_now()
    data = _encode_lead_fields(fields)
    data.setdefault("stage", "new")
    data["created_at"] = now
    data["updated_at"] = now
    cols = ", ".join(data)
    marks = ", ".join("?" for _ in data)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(f"INSERT INTO leads ({cols}) VALUES ({marks})", list(data.values()))
        lead_id = cur.lastrowid
        for kind, value in identities:
            if value:
                conn.execute(
                    "INSERT INTO lead_identities (lead_id, kind, value, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (lead_id, kind, value, now),
                )
        conn.commit()
        return lead_id


def get_lead(lead_id: int, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _lead_dict(conn.execute("SELECT * FROM leads WHERE id = ?", (lead_id,)).fetchone())


def update_lead(lead_id: int, db_path: str = DB_PATH, **fields) -> None:
    """Write the given lead columns. Unknown keys are ignored."""
    data = _encode_lead_fields(fields)
    if not data:
        return
    data["updated_at"] = outreach_now()
    sets = ", ".join(f"{key} = ?" for key in data)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE leads SET {sets} WHERE id = ?", (*data.values(), lead_id))
        conn.commit()


def find_lead_by_identity(kind: str, value: str, db_path: str = DB_PATH) -> int | None:
    if not value:
        return None
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT lead_id FROM lead_identities WHERE kind = ? AND value = ?", (kind, value)
        ).fetchone()
        return row[0] if row else None


def add_lead_identity(lead_id: int, kind: str, value: str, db_path: str = DB_PATH) -> bool:
    """Give a lead an identity. False if another lead already holds it."""
    if not value:
        return False
    with sqlite3.connect(db_path) as conn:
        holder = conn.execute(
            "SELECT lead_id FROM lead_identities WHERE kind = ? AND value = ?", (kind, value)
        ).fetchone()
        if holder:
            return holder[0] == lead_id
        conn.execute(
            "INSERT INTO lead_identities (lead_id, kind, value, created_at) VALUES (?, ?, ?, ?)",
            (lead_id, kind, value, outreach_now()),
        )
        conn.commit()
        return True


def list_lead_identities(lead_id: int, db_path: str = DB_PATH) -> list:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT kind, value FROM lead_identities WHERE lead_id = ? ORDER BY kind, value",
            (lead_id,))]


def list_leads(stage: str | None = None, source: str | None = None, search: str | None = None,
               call_consent: bool | None = None, limit: int = 500, offset: int = 0,
               db_path: str = DB_PATH) -> list:
    where, params = [], []
    if stage:
        where.append("stage = ?")
        params.append(stage)
    if source:
        where.append("source = ?")
        params.append(source)
    if call_consent is not None:
        where.append("call_consent = ?")
        params.append(1 if call_consent else 0)
    if search:
        like = f"%{search.strip().lower()}%"
        where.append("(LOWER(COALESCE(name,'')) LIKE ? OR LOWER(COALESCE(email,'')) LIKE ? "
                     "OR COALESCE(phone,'') LIKE ?)")
        params += [like, like, like]
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT * FROM leads{clause} ORDER BY score DESC, id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
        return [_lead_dict(r) for r in rows]


def lead_stage_counts(db_path: str = DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        counts = {stage: 0 for stage in LEAD_STAGES}
        for stage, n in conn.execute("SELECT stage, COUNT(*) FROM leads GROUP BY stage"):
            counts[stage or "new"] = n
        counts["opted_out"] = conn.execute(
            "SELECT COUNT(*) FROM leads WHERE opted_out_at IS NOT NULL").fetchone()[0]
        return counts


def set_lead_opt_out(lead_id: int, source: str, db_path: str = DB_PATH) -> int:
    """Opt a lead out and close their open drafts. Returns how many drafts closed."""
    now = outreach_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE leads SET opted_out_at = COALESCE(opted_out_at, ?), opt_out_source = "
            "COALESCE(opt_out_source, ?), next_follow_up_at = NULL, updated_at = ? WHERE id = ?",
            (now, source, now, lead_id),
        )
        cur = conn.execute(
            "UPDATE outreach_messages SET status = 'skipped', error = 'The lead opted out', "
            "updated_at = ? WHERE lead_id = ? AND status IN ('draft', 'needs_review')",
            (now, lead_id),
        )
        conn.commit()
        return cur.rowcount


def clear_lead_opt_out(lead_id: int, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE leads SET opted_out_at = NULL, opt_out_source = NULL, updated_at = ? "
            "WHERE id = ?",
            (outreach_now(), lead_id),
        )
        conn.commit()


def merge_leads(keep_id: int, drop_id: int, db_path: str = DB_PATH) -> None:
    """Fold ``drop_id`` into ``keep_id``: identities, messages and history move over.

    The merged lead keeps the most careful answer to every consent question: an
    opt-out or a do-not-contact on either side survives, and a consent stays only
    with the record of where it was given.
    """
    if keep_id == drop_id:
        raise ValueError("cannot merge a lead into itself")
    keep = get_lead(keep_id, db_path=db_path)
    drop = get_lead(drop_id, db_path=db_path)
    if not keep or not drop:
        raise ValueError("both leads must exist")
    merged = {
        "magnets": list(dict.fromkeys((keep["magnets"] or []) + (drop["magnets"] or []))),
        "tags": list(dict.fromkeys((keep["tags"] or []) + (drop["tags"] or []))),
        "do_not_contact": 1 if (keep["do_not_contact"] or drop["do_not_contact"]) else 0,
    }
    for key in ("name", "email", "phone", "kartra_id", "quiz_result", "timezone",
                "last_inbound_at", "last_contact_at"):
        if not keep.get(key) and drop.get(key):
            merged[key] = drop[key]
    for channel in ("sms", "call"):
        flag = f"{channel}_consent"
        if drop[flag] and not keep[flag]:
            merged[flag] = 1
            sources = [s for s in (keep.get("consent_source"), drop.get("consent_source")) if s]
            merged["consent_source"] = " | ".join(dict.fromkeys(sources))
            merged["consent_at"] = keep.get("consent_at") or drop.get("consent_at")
    if drop.get("opted_out_at") and not keep.get("opted_out_at"):
        merged["opted_out_at"] = drop["opted_out_at"]
        merged["opt_out_source"] = drop.get("opt_out_source")
    notes = [n for n in (keep.get("notes"), drop.get("notes")) if n]
    if len(notes) > 1:
        merged["notes"] = "\n\n".join(notes)
    with sqlite3.connect(db_path) as conn:
        # The kept lead's open item wins; the dropped lead's open drafts close.
        conn.execute(
            "UPDATE outreach_messages SET status = 'skipped', error = 'Merged into another lead', "
            "updated_at = ? WHERE lead_id = ? AND status IN ('draft', 'needs_review')",
            (outreach_now(), drop_id),
        )
        conn.execute("UPDATE outreach_messages SET lead_id = ? WHERE lead_id = ?", (keep_id, drop_id))
        conn.execute("UPDATE lead_identities SET lead_id = ? WHERE lead_id = ?", (keep_id, drop_id))
        conn.execute("DELETE FROM leads WHERE id = ?", (drop_id,))
        conn.commit()
    update_lead(keep_id, db_path=db_path, **merged)
    # Their Inbox conversation (status, labels, notes) folds into the kept one.
    rekey_inbox_conversation(f"lead:{drop_id}", f"lead:{keep_id}", db_path=db_path)


def create_lead_import_batch(filename: str, form_name: str, consent_types, consent_wording: str,
                             consent_date: str, covers_texts: bool, user_id: int | None = None,
                             db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO lead_import_batches (filename, form_name, consent_types, consent_wording, "
            "consent_date, covers_texts, user_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (filename, form_name, json.dumps(list(consent_types or [])), consent_wording,
             consent_date, 1 if covers_texts else 0, user_id, outreach_now()),
        )
        conn.commit()
        return cur.lastrowid


def finish_lead_import_batch(batch_id: int, total: int, added: int, updated: int, rejected: int,
                             db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE lead_import_batches SET rows_total = ?, rows_added = ?, rows_updated = ?, "
            "rows_rejected = ? WHERE id = ?",
            (total, added, updated, rejected, batch_id),
        )
        conn.commit()


def get_lead_import_batch(batch_id: int, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM lead_import_batches WHERE id = ?", (batch_id,)).fetchone()
        return dict(row) if row else None


# --- Outreach messages ---

def _message_dict(row) -> dict | None:
    if row is None:
        return None
    msg = dict(row)
    msg["context"] = _json_or(msg.get("context"), {})
    return msg


def add_outreach_message(channel: str, direction: str, status: str, body: str = "",
                         lead_id: int | None = None, kind: str | None = None, context=None,
                         based_on_message_id: int | None = None, external_id: str | None = None,
                         peer: str | None = None, error: str | None = None, attempts: int = 0,
                         sent_at: str | None = None, created_at: str | None = None,
                         db_path: str = DB_PATH) -> int | None:
    """Insert a message; returns its id, or None when an index refused it.

    None means the platform id was already stored (a repeat poll) or the lead
    already has an open item on this channel. Both are expected, so neither is
    an error for the caller.
    """
    now = outreach_now()
    try:
        with sqlite3.connect(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO outreach_messages (lead_id, channel, direction, kind, body, context, "
                "based_on_message_id, status, external_id, peer, error, attempts, created_at, "
                "updated_at, sent_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (lead_id, channel, direction, kind, body or "",
                 json.dumps(context or {}), based_on_message_id, status, external_id, peer,
                 error, attempts, created_at or now, now, sent_at),
            )
            conn.commit()
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def get_outreach_message(message_id: int, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _message_dict(conn.execute(
            "SELECT * FROM outreach_messages WHERE id = ?", (message_id,)).fetchone())


def find_outreach_message(channel: str, external_id: str, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _message_dict(conn.execute(
            "SELECT * FROM outreach_messages WHERE channel = ? AND external_id = ?",
            (channel, external_id)).fetchone())


def update_outreach_message(message_id: int, db_path: str = DB_PATH, **fields) -> None:
    data = {k: v for k, v in fields.items() if k in _MESSAGE_UPDATABLE}
    if "context" in data and not isinstance(data["context"], str):
        data["context"] = json.dumps(data["context"] or {})
    if not data:
        return
    data["updated_at"] = outreach_now()
    sets = ", ".join(f"{key} = ?" for key in data)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE outreach_messages SET {sets} WHERE id = ?", (*data.values(), message_id))
        conn.commit()


def list_lead_messages(lead_id: int, channel: str | None = None, db_path: str = DB_PATH) -> list:
    """A lead's whole history, oldest first: texts both ways, calls, drafts."""
    sql = "SELECT * FROM outreach_messages WHERE lead_id = ?"
    params = [lead_id]
    if channel:
        sql += " AND channel = ?"
        params.append(channel)
    sql += " ORDER BY COALESCE(sent_at, created_at), id"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_message_dict(r) for r in conn.execute(sql, params)]


def open_outreach_item(lead_id: int, channel: str, db_path: str = DB_PATH) -> dict | None:
    marks = ", ".join("?" for _ in OUTREACH_OPEN_STATUSES)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _message_dict(conn.execute(
            f"SELECT * FROM outreach_messages WHERE lead_id = ? AND channel = ? "
            f"AND status IN ({marks})", (lead_id, channel, *OUTREACH_OPEN_STATUSES)).fetchone())


def list_outreach_queue(db_path: str = DB_PATH) -> list:
    """Everything waiting on the owner: drafts, failures to look at, unmatched texts.

    Social messages never wait here on their own: the worker triages each one
    into a draft (which does) or a skip. Direct messages are answered from the
    Inbox, so their sends never wait here either.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM outreach_messages
            WHERE (direction = 'out' AND status IN ('draft', 'needs_review', 'unknown', 'failed')
                   AND channel NOT IN ('call', 'instagram_dm', 'facebook_dm'))
               OR (direction = 'in' AND channel = 'sms' AND lead_id IS NULL AND status = 'received')
            ORDER BY CASE status WHEN 'unknown' THEN 0 WHEN 'received' THEN 1
                                 WHEN 'failed' THEN 2 WHEN 'needs_review' THEN 3 ELSE 4 END,
                     created_at DESC, id DESC
            """
        ).fetchall()
        return [_message_dict(r) for r in rows]


def claim_outreach_message(message_id: int, body: str, user_id: int, check,
                           db_path: str = DB_PATH):
    """Atomically check and claim a draft for sending.

    Runs ``check(conn, message, lead)`` and the draft -> sending update inside one
    ``BEGIN IMMEDIATE`` transaction, so two sends of the same draft (a double
    click, a second tab) and two drafts racing the per-lead caps are decided one
    at a time. ``check`` returns ``None`` to go ahead or ``(http_status, reason)``
    to refuse. Returns ``(message, lead, None)`` on a claim, or
    ``(message, lead, (http_status, reason))`` on a refusal, with nothing written.
    """
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("BEGIN IMMEDIATE")
        message = _message_dict(conn.execute(
            "SELECT * FROM outreach_messages WHERE id = ?", (message_id,)).fetchone())
        if message is None:
            conn.execute("ROLLBACK")
            return None, None, (404, "That message no longer exists")
        lead = _lead_dict(conn.execute(
            "SELECT * FROM leads WHERE id = ?", (message["lead_id"],)).fetchone()) \
            if message["lead_id"] else None
        if message["status"] not in ("draft", "needs_review"):
            conn.execute("ROLLBACK")
            return message, lead, (409, f"This message is already {message['status']}")
        refusal = check(conn, message, lead)
        if refusal:
            conn.execute("ROLLBACK")
            return message, lead, refusal
        cur = conn.execute(
            "UPDATE outreach_messages SET status = 'sending', body = ?, sent_by = ?, "
            "attempts = attempts + 1, sent_at = ?, error = NULL, updated_at = ? "
            "WHERE id = ? AND status IN ('draft', 'needs_review')",
            (body, user_id, outreach_now(), outreach_now(), message_id),
        )
        if cur.rowcount != 1:
            conn.execute("ROLLBACK")
            return message, lead, (409, "This message was just sent from somewhere else")
        conn.execute("COMMIT")
        message.update(status="sending", body=body, sent_by=user_id)
        return message, lead, None
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()


def record_outreach_sent(message_id: int, external_id: str | None, status: str = "sent",
                         error: str | None = None, db_path: str = DB_PATH) -> None:
    """Store a send's outcome. A poll may have stored the same platform id first,
    as a message sent outside Insights; that copy is ours, so it is dropped."""
    now = outreach_now()
    with sqlite3.connect(db_path) as conn:
        msg = conn.execute("SELECT channel FROM outreach_messages WHERE id = ?",
                           (message_id,)).fetchone()
        if msg and external_id:
            conn.execute(
                "DELETE FROM outreach_messages WHERE channel = ? AND external_id = ? AND id != ? "
                "AND kind = 'external'",
                (msg[0], external_id, message_id),
            )
        conn.execute(
            "UPDATE outreach_messages SET status = ?, external_id = COALESCE(?, external_id), "
            "error = ?, updated_at = ? WHERE id = ?",
            (status, external_id, error, now, message_id),
        )
        conn.commit()


def count_lead_outbound_since(lead_id: int, since: str, db_path: str = DB_PATH) -> int:
    """Texts and calls that may have reached this lead since ``since`` (UTC)."""
    marks = ", ".join("?" for _ in OUTREACH_REACHED_STATUSES)
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            f"SELECT COUNT(*) FROM outreach_messages WHERE lead_id = ? AND direction = 'out' "
            f"AND status IN ({marks}) AND COALESCE(sent_at, created_at) >= ?",
            (lead_id, *OUTREACH_REACHED_STATUSES, since),
        ).fetchone()[0]


def count_outreach_sent_since(since: str, channel: str = "sms", db_path: str = DB_PATH) -> int:
    """Messages Insights itself sent on a channel since ``since`` (UTC)."""
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM outreach_messages WHERE channel = ? AND direction = 'out' "
            "AND status IN ('sending', 'sent', 'delivered', 'unknown') AND sent_at >= ?",
            (channel, since),
        ).fetchone()[0]


def count_agent_drafts_since(since: str, db_path: str = DB_PATH) -> int:
    """Drafts the worker wrote since ``since`` (UTC), whatever became of them."""
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM outreach_messages WHERE direction = 'out' "
            "AND kind IN ('opener', 'continuation', 'follow_up') AND created_at >= ? "
            "AND json_extract(context, '$.by') = 'agent'",
            (since,),
        ).fetchone()[0]


def lead_reached_before(lead_id: int, channel: str = "sms", db_path: str = DB_PATH) -> bool:
    """Has anything on this channel possibly reached the lead already?"""
    marks = ", ".join("?" for _ in OUTREACH_REACHED_STATUSES)
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            f"SELECT 1 FROM outreach_messages WHERE lead_id = ? AND channel = ? "
            f"AND direction = 'out' AND status IN ({marks}) LIMIT 1",
            (lead_id, channel, *OUTREACH_REACHED_STATUSES),
        ).fetchone() is not None


def last_lead_message(lead_id: int, channel: str, direction: str,
                      db_path: str = DB_PATH) -> dict | None:
    """The lead's latest inbound message, or latest outbound one that may have
    reached them, on a channel."""
    if direction == "in":
        statuses = ("received",)
    else:
        statuses = OUTREACH_REACHED_STATUSES
    marks = ", ".join("?" for _ in statuses)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _message_dict(conn.execute(
            f"SELECT * FROM outreach_messages WHERE lead_id = ? AND channel = ? "
            f"AND direction = ? AND status IN ({marks}) "
            f"ORDER BY COALESCE(sent_at, created_at) DESC, id DESC LIMIT 1",
            (lead_id, channel, direction, *statuses)).fetchone())


def leads_awaiting_reply(channel: str = "sms", db_path: str = DB_PATH) -> list:
    """Leads whose latest message on the channel is theirs, with nothing open.

    These are the conversations to continue. Opted-out and do-not-contact leads
    are left out, and so is a lead with a send whose outcome is still unknown,
    and one whose reply to that latest message the owner skipped or saw fail.
    """
    reached = ", ".join(f"'{s}'" for s in OUTREACH_REACHED_STATUSES)
    open_ = ", ".join(f"'{s}'" for s in OUTREACH_OPEN_STATUSES)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT l.*, (SELECT MAX(id) FROM outreach_messages i
                         WHERE i.lead_id = l.id AND i.channel = ? AND i.direction = 'in'
                           AND i.status = 'received') AS last_in_id
            FROM leads l
            WHERE l.opted_out_at IS NULL AND COALESCE(l.do_not_contact, 0) = 0
              AND EXISTS (SELECT 1 FROM outreach_messages i WHERE i.lead_id = l.id
                          AND i.channel = ? AND i.direction = 'in' AND i.status = 'received')
              AND NOT EXISTS (SELECT 1 FROM outreach_messages o WHERE o.lead_id = l.id
                          AND o.channel = ? AND o.status IN ({open_}, 'unknown'))
              AND (SELECT MAX(COALESCE(i.sent_at, i.created_at)) FROM outreach_messages i
                   WHERE i.lead_id = l.id AND i.channel = ? AND i.direction = 'in'
                     AND i.status = 'received')
                  > COALESCE((SELECT MAX(COALESCE(o.sent_at, o.created_at)) FROM outreach_messages o
                   WHERE o.lead_id = l.id AND o.channel = ? AND o.direction = 'out'
                     AND o.status IN ({reached})), '')
              AND NOT EXISTS (SELECT 1 FROM outreach_messages s WHERE s.lead_id = l.id
                   AND s.channel = ? AND s.direction = 'out' AND s.status IN ('skipped', 'failed')
                   AND s.based_on_message_id = (SELECT MAX(id) FROM outreach_messages i
                        WHERE i.lead_id = l.id AND i.channel = ? AND i.direction = 'in'
                          AND i.status = 'received'))
            ORDER BY l.score DESC, l.id
            """,
            (channel, channel, channel, channel, channel, channel, channel),
        ).fetchall()
        return [_lead_dict(r) | {"last_in_id": r["last_in_id"]} for r in rows]


def leads_needing_opener(limit: int, db_path: str = DB_PATH) -> list:
    """New leads who agreed to texts and have never had a text drafted, best first.

    Any earlier outbound text counts, even a skipped or failed one: the owner has
    already seen this lead, so the worker does not keep offering a new opener.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT * FROM leads l
            WHERE l.sms_consent = 1 AND l.opted_out_at IS NULL
              AND COALESCE(l.do_not_contact, 0) = 0 AND l.phone IS NOT NULL AND l.phone != ''
              AND l.stage = 'new'
              AND NOT EXISTS (SELECT 1 FROM outreach_messages m WHERE m.lead_id = l.id
                              AND m.channel = 'sms' AND m.direction = 'out')
            ORDER BY l.score DESC, l.id
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [_lead_dict(r) for r in rows]


def leads_due_follow_up(now: str, max_follow_ups: int, db_path: str = DB_PATH) -> list:
    """Leads who went quiet after our last text and are due a nudge."""
    open_ = ", ".join(f"'{s}'" for s in OUTREACH_OPEN_STATUSES)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT * FROM leads l
            WHERE l.next_follow_up_at IS NOT NULL AND l.next_follow_up_at <= ?
              AND COALESCE(l.follow_ups_sent, 0) < ?
              AND l.opted_out_at IS NULL AND COALESCE(l.do_not_contact, 0) = 0
              AND l.stage NOT IN ('booked', 'enrolled', 'not_fit')
              AND NOT EXISTS (SELECT 1 FROM outreach_messages m WHERE m.lead_id = l.id
                              AND m.channel = 'sms' AND m.status IN ({open_}, 'unknown'))
            ORDER BY l.next_follow_up_at, l.id
            """,
            (now, max_follow_ups),
        ).fetchall()
        return [_lead_dict(r) for r in rows]


def outreach_messages_with_status(status: str, older_than: str | None = None,
                                  newer_than: str | None = None, channel: str = "sms",
                                  db_path: str = DB_PATH) -> list:
    sql = "SELECT * FROM outreach_messages WHERE status = ? AND channel = ?"
    params = [status, channel]
    if older_than:
        sql += " AND updated_at < ?"
        params.append(older_than)
    if newer_than:
        sql += " AND COALESCE(sent_at, created_at) >= ?"
        params.append(newer_than)
    sql += " ORDER BY id"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_message_dict(r) for r in conn.execute(sql, params)]


def link_unmatched_messages(peer: str, lead_id: int, channel: str = "sms",
                            db_path: str = DB_PATH) -> int:
    """Attach every unmatched message from ``peer`` to a lead."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "UPDATE outreach_messages SET lead_id = ?, updated_at = ? "
            "WHERE lead_id IS NULL AND channel = ? AND peer = ?",
            (lead_id, outreach_now(), channel, peer),
        )
        conn.commit()
        return cur.rowcount


def get_watch(platform: str, account_id: int, post_id: str, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM outreach_watch WHERE platform = ? AND account_id = ? AND post_id = ?",
            (platform, account_id, str(post_id))).fetchone()
        return dict(row) if row else None


def set_watch(platform: str, account_id: int, post_id: str, seen_count: int,
              db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO outreach_watch (platform, account_id, post_id, seen_count, checked_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(platform, account_id, post_id) DO UPDATE SET "
            "seen_count = excluded.seen_count, checked_at = excluded.checked_at",
            (platform, account_id, str(post_id), seen_count, outreach_now()))
        conn.commit()


def social_items_to_triage(limit: int = 50, db_path: str = DB_PATH) -> list:
    """Social messages that arrived and have not been looked at yet, oldest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM outreach_messages WHERE direction = 'in' AND status = 'received' "
            "AND channel IN ('threads', 'instagram', 'facebook', 'twitter') "
            "AND json_extract(context, '$.triage') IS NULL ORDER BY id LIMIT ?",
            (limit,)).fetchall()
        return [_message_dict(r) for r in rows]


def outreach_messages_in_conversation(channel: str, root_id: str, db_path: str = DB_PATH) -> list:
    """Every stored message of one social conversation (one of the owner's posts), oldest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM outreach_messages WHERE channel = ? "
            "AND json_extract(context, '$.root_id') = ? ORDER BY COALESCE(sent_at, created_at), id",
            (channel, str(root_id))).fetchall()
        return [_message_dict(r) for r in rows]


# ── Inbox ───────────────────────────────────────────────────────────────────
#
# The Inbox is a view over outreach_messages: one conversation per person,
# whatever channel they used. These tables hold only what the view adds: each
# conversation's status, assignee, labels and read mark, the team's private
# notes, and canned replies. A conversation is named by a key: "lead:<id>" once
# the person is a lead, otherwise "<platform>:<identity>" (the same kind and
# value a lead identity would have), so a person found again later is the same
# conversation.

INBOX_STATUSES = ("open", "snoozed", "resolved")

# Direct-message channels. Their rows live in outreach_messages beside texts
# and comments; the platform's thread id is kept as the conversation root.
DM_CHANNELS = ("instagram_dm", "facebook_dm")

# Which lead-identity kind each channel's people are recognised by.
INBOX_IDENTITY_KIND = {
    "sms": "phone", "threads": "threads", "instagram": "instagram",
    "instagram_dm": "instagram", "facebook": "facebook", "facebook_dm": "facebook",
    "twitter": "twitter",
}

# What a conversation shows: everything that arrived, and what went out or may
# have. Drafts live in the composer, not the thread.
INBOX_VISIBLE_OUT = ("sending", "sent", "delivered", "external", "unknown", "failed", "logged")

_INBOX_KEY_SQL = """
    CASE
      WHEN m.lead_id IS NOT NULL THEN 'lead:' || m.lead_id
      WHEN m.channel = 'sms' THEN 'phone:' || COALESCE(m.peer, '')
      WHEN m.channel IN ('facebook', 'facebook_dm', 'twitter') THEN
        (CASE m.channel WHEN 'twitter' THEN 'twitter:' ELSE 'facebook:' END) ||
        COALESCE(NULLIF(json_extract(m.context, '$.author_id'), ''),
                 LOWER(COALESCE(json_extract(m.context, '$.author'), '')))
      WHEN m.channel IN ('instagram', 'instagram_dm') THEN
        'instagram:' || LOWER(COALESCE(json_extract(m.context, '$.author'), ''))
      WHEN m.channel = 'threads' THEN
        'threads:' || LOWER(COALESCE(json_extract(m.context, '$.author'), ''))
      ELSE 'message:' || m.id
    END
"""

_INBOX_VISIBLE_SQL = (
    "(m.direction = 'in' OR m.status IN ({out}) OR m.channel = 'call') "
    "AND NOT (m.lead_id IS NULL AND m.direction = 'in' "
    "AND COALESCE(json_extract(m.context, '$.triage'), '') = 'skip')"
).format(out=", ".join(f"'{s}'" for s in INBOX_VISIBLE_OUT))


def _init_inbox_tables(conn) -> None:
    """Create the inbox tables. Called from init_db; safe to run repeatedly."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inbox_conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL DEFAULT 'open',
            status_mark INTEGER DEFAULT 0,
            snoozed_until TEXT,
            assignee_id INTEGER,
            labels TEXT DEFAULT '[]',
            read_mark INTEGER DEFAULT 0,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS inbox_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            user_id INTEGER,
            body TEXT NOT NULL,
            created_at TEXT,
            FOREIGN KEY(conversation_id) REFERENCES inbox_conversations(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS canned_responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            short_code TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    for stmt in (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_canned_short_code "
        "ON canned_responses(short_code COLLATE NOCASE)",
        "CREATE INDEX IF NOT EXISTS idx_inbox_notes_conversation "
        "ON inbox_notes(conversation_id, created_at)",
    ):
        conn.execute(stmt)


def _inbox_state_dict(row) -> dict | None:
    if row is None:
        return None
    state = dict(row)
    state["labels"] = _json_or(state.get("labels"), [])
    return state


def inbox_message_key(message: dict) -> str:
    """The conversation key of one stored message, as the SQL grouping computes it."""
    if message.get("lead_id"):
        return f"lead:{message['lead_id']}"
    channel = message.get("channel")
    context = message.get("context") or {}
    if channel == "sms":
        return f"phone:{message.get('peer') or ''}"
    author = (context.get("author") or "").lower()
    if channel in ("facebook", "facebook_dm", "twitter"):
        prefix = "twitter" if channel == "twitter" else "facebook"
        return f"{prefix}:{context.get('author_id') or author}"
    if channel in ("instagram", "instagram_dm", "threads"):
        prefix = "threads" if channel == "threads" else "instagram"
        return f"{prefix}:{author}"
    return f"message:{message.get('id')}"


def inbox_groups(db_path: str = DB_PATH) -> list:
    """Every conversation with its latest activity, unread count and stored state.

    One row per key, newest activity first. Keys with no stored state come back
    with ``state`` None (an open conversation nobody has touched).
    """
    sql = f"""
        WITH v AS (
            SELECT m.id, m.lead_id, m.channel, m.direction, m.status,
                   COALESCE(m.sent_at, m.created_at) AS at, {_INBOX_KEY_SQL} AS key
            FROM outreach_messages m WHERE {_INBOX_VISIBLE_SQL}
        )
        SELECT v.key, MAX(v.id) AS last_id,
               MAX(CASE WHEN v.direction = 'in' THEN v.id END) AS last_in_id,
               MAX(CASE WHEN v.direction = 'out' THEN v.id END) AS last_out_id,
               MAX(v.at) AS last_at, MAX(v.lead_id) AS lead_id,
               GROUP_CONCAT(DISTINCT v.channel) AS channels,
               SUM(CASE WHEN v.direction = 'in' AND v.id > COALESCE(c.read_mark, 0)
                        THEN 1 ELSE 0 END) AS unread,
               c.id AS state_id
        FROM v LEFT JOIN inbox_conversations c ON c.key = v.key
        GROUP BY v.key
        ORDER BY last_at DESC, last_id DESC
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        groups = [dict(r) for r in conn.execute(sql)]
        states = {r["id"]: _inbox_state_dict(r)
                  for r in conn.execute("SELECT * FROM inbox_conversations")}
    for group in groups:
        group["channels"] = sorted(set((group.get("channels") or "").split(",")) - {""})
        group["state"] = states.get(group.pop("state_id"))
    return groups


def inbox_messages_for_key(key: str, db_path: str = DB_PATH) -> list:
    """Every visible message of one conversation, oldest first."""
    sql = (f"SELECT m.* FROM outreach_messages m WHERE {_INBOX_VISIBLE_SQL} "
           f"AND ({_INBOX_KEY_SQL}) = ? ORDER BY COALESCE(m.sent_at, m.created_at), m.id")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_message_dict(r) for r in conn.execute(sql, (key,))]


def inbox_open_drafts_for_key(key: str, db_path: str = DB_PATH) -> list:
    """The agent's open drafts in one conversation (one per channel at most)."""
    marks = ", ".join("?" for _ in OUTREACH_OPEN_STATUSES)
    sql = (f"SELECT m.* FROM outreach_messages m WHERE m.direction = 'out' "
           f"AND m.status IN ({marks}) AND ({_INBOX_KEY_SQL}) = ? ORDER BY m.id")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_message_dict(r) for r in conn.execute(sql, (*OUTREACH_OPEN_STATUSES, key))]


def get_inbox_state(conversation_id: int | None = None, key: str | None = None,
                    db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if conversation_id is not None:
            row = conn.execute("SELECT * FROM inbox_conversations WHERE id = ?",
                               (conversation_id,)).fetchone()
        else:
            row = conn.execute("SELECT * FROM inbox_conversations WHERE key = ?", (key,)).fetchone()
        return _inbox_state_dict(row)


def ensure_inbox_state(key: str, db_path: str = DB_PATH) -> dict:
    """The stored state of a conversation, created (open, unread) if it has none."""
    now = outreach_now()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO inbox_conversations (key, status, created_at, updated_at) "
            "VALUES (?, 'open', ?, ?)", (key, now, now))
        conn.commit()
    return get_inbox_state(key=key, db_path=db_path)


_INBOX_UPDATABLE = {"status", "status_mark", "snoozed_until", "assignee_id", "labels", "read_mark"}


def update_inbox_state(conversation_id: int, db_path: str = DB_PATH, **fields) -> None:
    data = {k: v for k, v in fields.items() if k in _INBOX_UPDATABLE}
    if "labels" in data and not isinstance(data["labels"], str):
        data["labels"] = json.dumps(list(data["labels"] or []))
    if not data:
        return
    data["updated_at"] = outreach_now()
    sets = ", ".join(f"{key} = ?" for key in data)
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE inbox_conversations SET {sets} WHERE id = ?",
                     (*data.values(), conversation_id))
        conn.commit()


def _merge_inbox_rows(conn, keep_id: int, drop_id: int) -> None:
    """Fold one conversation's state into another: labels join, notes move,
    the kept row's status and assignee win unless it has none."""
    rows = {r[0]: r for r in conn.execute(
        "SELECT id, labels, assignee_id, read_mark FROM inbox_conversations WHERE id IN (?, ?)",
        (keep_id, drop_id))}
    keep, drop = rows.get(keep_id), rows.get(drop_id)
    if not keep or not drop:
        return
    labels = list(dict.fromkeys(_json_or(keep[1], []) + _json_or(drop[1], [])))
    conn.execute(
        "UPDATE inbox_conversations SET labels = ?, assignee_id = COALESCE(assignee_id, ?), "
        "read_mark = MAX(COALESCE(read_mark, 0), ?), updated_at = ? WHERE id = ?",
        (json.dumps(labels), drop[2], drop[3] or 0, outreach_now(), keep_id))
    conn.execute("UPDATE inbox_notes SET conversation_id = ? WHERE conversation_id = ?",
                 (keep_id, drop_id))
    conn.execute("DELETE FROM inbox_conversations WHERE id = ?", (drop_id,))


def rekey_inbox_conversation(old_key: str, new_key: str, db_path: str = DB_PATH) -> None:
    """A person's messages now group under ``new_key`` (they became a lead, or two
    leads merged): their conversation's state follows them."""
    if old_key == new_key:
        return
    with sqlite3.connect(db_path) as conn:
        old = conn.execute("SELECT id FROM inbox_conversations WHERE key = ?", (old_key,)).fetchone()
        if not old:
            return
        new = conn.execute("SELECT id FROM inbox_conversations WHERE key = ?", (new_key,)).fetchone()
        if new:
            _merge_inbox_rows(conn, new[0], old[0])
        else:
            conn.execute("UPDATE inbox_conversations SET key = ?, updated_at = ? WHERE id = ?",
                         (new_key, outreach_now(), old[0]))
        conn.commit()


def adopt_orphan_inbox_states(live_keys, db_path: str = DB_PATH) -> int:
    """Conversation states whose key no longer has messages, because the person
    became a lead since: move each onto its lead's conversation. Returns how many moved."""
    live = set(live_keys)
    moved = 0
    with sqlite3.connect(db_path) as conn:
        orphans = [r for r in conn.execute("SELECT id, key FROM inbox_conversations")
                   if r[1] not in live and not r[1].startswith("lead:")]
    for _row_id, key in orphans:
        kind, _sep, value = key.partition(":")
        lead_id = find_lead_by_identity(kind, value, db_path=db_path) if value else None
        if lead_id:
            rekey_inbox_conversation(key, f"lead:{lead_id}", db_path=db_path)
            moved += 1
    return moved


def add_inbox_note(conversation_id: int, user_id: int | None, body: str,
                   db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO inbox_notes (conversation_id, user_id, body, created_at) VALUES (?, ?, ?, ?)",
            (conversation_id, user_id, body, outreach_now()))
        conn.commit()
        return cur.lastrowid


def list_inbox_notes(conversation_id: int, db_path: str = DB_PATH) -> list:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT n.*, u.username FROM inbox_notes n LEFT JOIN users u ON u.id = n.user_id "
            "WHERE n.conversation_id = ? ORDER BY n.created_at, n.id", (conversation_id,))]


def delete_inbox_note(note_id: int, db_path: str = DB_PATH) -> bool:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM inbox_notes WHERE id = ?", (note_id,))
        conn.commit()
        return cur.rowcount > 0


def inbox_label_names(db_path: str = DB_PATH) -> list:
    """Every label in use, for the label picker."""
    names = set()
    with sqlite3.connect(db_path) as conn:
        for (labels,) in conn.execute("SELECT labels FROM inbox_conversations"):
            names.update(_json_or(labels, []))
    return sorted(names, key=str.lower)


# --- Canned replies ---

def list_canned_responses(db_path: str = DB_PATH) -> list:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM canned_responses ORDER BY short_code COLLATE NOCASE")]


def get_canned_response(canned_id: int, db_path: str = DB_PATH) -> dict | None:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM canned_responses WHERE id = ?", (canned_id,)).fetchone()
        return dict(row) if row else None


def save_canned_response(short_code: str, content: str, canned_id: int | None = None,
                         db_path: str = DB_PATH) -> int | None:
    """Create or edit a canned reply. Returns its id, or None when the short code is taken."""
    now = outreach_now()
    try:
        with sqlite3.connect(db_path) as conn:
            if canned_id:
                conn.execute("UPDATE canned_responses SET short_code = ?, content = ?, updated_at = ? "
                             "WHERE id = ?", (short_code, content, now, canned_id))
                conn.commit()
                return canned_id
            cur = conn.execute("INSERT INTO canned_responses (short_code, content, created_at, "
                               "updated_at) VALUES (?, ?, ?, ?)", (short_code, content, now, now))
            conn.commit()
            return cur.lastrowid
    except sqlite3.IntegrityError:
        return None


def delete_canned_response(canned_id: int, db_path: str = DB_PATH) -> bool:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM canned_responses WHERE id = ?", (canned_id,))
        conn.commit()
        return cur.rowcount > 0


def outreach_messages_by_ids(ids, db_path: str = DB_PATH) -> dict:
    """``{id: message}`` for the given ids (missing ones are left out)."""
    ids = [int(i) for i in ids if i]
    if not ids:
        return {}
    marks = ", ".join("?" for _ in ids)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return {r["id"]: _message_dict(r) for r in conn.execute(
            f"SELECT * FROM outreach_messages WHERE id IN ({marks})", ids)}


def inbox_keys_matching(text: str, db_path: str = DB_PATH) -> set:
    """Conversation keys with a visible message, or a sender, containing ``text``."""
    like = f"%{text}%"
    sql = (f"SELECT DISTINCT ({_INBOX_KEY_SQL}) FROM outreach_messages m WHERE {_INBOX_VISIBLE_SQL} "
           "AND (m.body LIKE ? OR m.peer LIKE ? OR json_extract(m.context, '$.author') LIKE ? "
           "OR json_extract(m.context, '$.author_name') LIKE ?)")
    with sqlite3.connect(db_path) as conn:
        return {r[0] for r in conn.execute(sql, (like, like, like, like))}


def link_inbox_key_to_lead(key: str, lead_id: int, db_path: str = DB_PATH) -> int:
    """Give every lead-less message of one conversation to ``lead_id``, and move
    the conversation's state with them. Returns how many messages moved."""
    sql = (f"UPDATE outreach_messages SET lead_id = ?, updated_at = ? WHERE id IN ("
           f"SELECT m.id FROM outreach_messages m WHERE m.lead_id IS NULL "
           f"AND ({_INBOX_KEY_SQL}) = ?)")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(sql, (lead_id, outreach_now(), key))
        conn.commit()
        moved = cur.rowcount
    rekey_inbox_conversation(key, f"lead:{lead_id}", db_path=db_path)
    return moved


def discard_unsent_draft(message_id: int, db_path: str = DB_PATH) -> bool:
    """Delete a draft the Inbox created for a send that was refused, so it does
    not linger in the Outreach queue. Only a row still in draft is removed."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM outreach_messages WHERE id = ? AND status = 'draft' "
                           "AND direction = 'out'", (message_id,))
        conn.commit()
        return cur.rowcount > 0


# --- Brands: who each account speaks for ---
#
# One row per business the owner posts as. A connected account names its brand
# in social_accounts.brand_id, and the accounts a post is aimed at decide which
# brand writes it. An article or a brief has no account of its own, so it can
# carry a choice: NULL means "not chosen" (the accounts or the default brand
# decide), BRAND_NONE means "no brand, on purpose", anything else is a brand id.
#
# A brand is a draft until the owner has read and saved it. Drafts never write.

BRAND_NONE = 0

BRAND_TEXT_FIELDS = ("name", "website", "summary", "audience", "goal", "offers", "voice", "avoid")
_BRAND_JSON = {"colors": list, "sources": dict, "draft": dict, "designs": list}
_BRAND_UPDATABLE = set(BRAND_TEXT_FIELDS) | set(_BRAND_JSON) | {"logo_url", "status"}


def _init_brand_tables(conn) -> None:
    """Create the brands table and the columns that point at it. Safe to repeat."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS brands (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            website TEXT,
            summary TEXT,
            audience TEXT,
            goal TEXT,
            offers TEXT,
            voice TEXT,
            avoid TEXT,
            colors TEXT,
            logo_url TEXT,
            status TEXT NOT NULL DEFAULT 'draft',
            is_default INTEGER NOT NULL DEFAULT 0,
            sources TEXT,
            draft TEXT,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    for table in ("social_accounts", "articles", "content_briefs"):
        columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
        if columns and "brand_id" not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN brand_id INTEGER")


def _brand_dict(row) -> Optional[dict]:
    if row is None:
        return None
    brand = dict(row)
    for key in BRAND_TEXT_FIELDS + ("logo_url",):
        brand[key] = brand.get(key) or ""
    for key, kind in _BRAND_JSON.items():
        value = _json_or(brand.get(key), None)
        brand[key] = value if isinstance(value, kind) else kind()
    return brand


def create_brand(db_path: str = DB_PATH, **fields) -> int:
    """Start a brand as a draft and return its id."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        brand_id = conn.execute(
            "INSERT INTO brands (created_at, updated_at) VALUES (?, ?)", (now, now)).lastrowid
        conn.commit()
    update_brand(brand_id, db_path=db_path, **fields)
    return brand_id


def update_brand(brand_id: int, db_path: str = DB_PATH, **fields) -> bool:
    """Write the given columns of a brand. Unknown keys are ignored. False if the id is unknown."""
    sets, params = [], []
    for key, value in fields.items():
        if key not in _BRAND_UPDATABLE:
            continue
        sets.append(f"{key} = ?")
        params.append(json.dumps(value) if key in _BRAND_JSON else value)
    sets.append("updated_at = ?")
    params += [datetime.utcnow().isoformat(timespec="seconds"), brand_id]
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(f"UPDATE brands SET {', '.join(sets)} WHERE id = ?", params)
        # The first brand to be ready is the default: with one brand there is
        # nothing to choose, and with none ready there is nothing to point at.
        conn.execute(
            "UPDATE brands SET is_default = 1 WHERE id = (SELECT MIN(id) FROM brands "
            "WHERE status = 'ready') AND NOT EXISTS "
            "(SELECT 1 FROM brands WHERE is_default = 1 AND status = 'ready')")
        conn.commit()
        return cur.rowcount > 0


def get_brand(brand_id, db_path: str = DB_PATH) -> Optional[dict]:
    """One brand by id, or None."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return _brand_dict(conn.execute(
            "SELECT * FROM brands WHERE id = ?", (brand_id,)).fetchone())


def list_brands(ready_only: bool = False, db_path: str = DB_PATH) -> List[dict]:
    """Every brand, the default first, then oldest first."""
    sql = "SELECT * FROM brands"
    if ready_only:
        sql += " WHERE status = 'ready'"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [_brand_dict(row) for row in conn.execute(sql + " ORDER BY is_default DESC, id")]


def get_default_brand(db_path: str = DB_PATH) -> Optional[dict]:
    """The brand that writes when no account decides, or None before one is ready."""
    ready = list_brands(ready_only=True, db_path=db_path)
    return ready[0] if ready else None


def set_default_brand(brand_id: int, db_path: str = DB_PATH) -> bool:
    """Make a ready brand the default. False if there is no such ready brand."""
    with sqlite3.connect(db_path) as conn:
        if not conn.execute("SELECT 1 FROM brands WHERE id = ? AND status = 'ready'",
                            (brand_id,)).fetchone():
            return False
        conn.execute("UPDATE brands SET is_default = (id = ?)", (brand_id,))
        conn.commit()
        return True


def set_brand_accounts(brand_id: int, account_ids, db_path: str = DB_PATH) -> None:
    """Make exactly these accounts speak for a brand.

    An account speaks for one brand, so one that spoke for another moves here,
    and one of this brand's that is not named stops speaking for it.
    """
    ids = [int(i) for i in account_ids]
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE social_accounts SET brand_id = NULL WHERE brand_id = ?", (brand_id,))
        conn.executemany("UPDATE social_accounts SET brand_id = ? WHERE id = ?",
                         [(brand_id, i) for i in ids])
        conn.commit()


def delete_brand(brand_id: int, db_path: str = DB_PATH) -> bool:
    """Delete a brand. Its accounts, articles and briefs stay, with no brand chosen."""
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute("DELETE FROM brands WHERE id = ?", (brand_id,))
        for table in ("social_accounts", "articles", "content_briefs"):
            conn.execute(f"UPDATE {table} SET brand_id = NULL WHERE brand_id = ?", (brand_id,))
        # What it already approved stays in the queue; the rest of its plan goes with it.
        conn.execute("DELETE FROM strategies WHERE brand_id = ?", (brand_id,))
        conn.execute("DELETE FROM planned_posts WHERE brand_id = ? AND status != 'approved'", (brand_id,))
        conn.execute(
            "UPDATE brands SET is_default = 1 WHERE id = (SELECT MIN(id) FROM brands "
            "WHERE status = 'ready') AND NOT EXISTS "
            "(SELECT 1 FROM brands WHERE is_default = 1 AND status = 'ready')")
        conn.commit()
        return cur.rowcount > 0


def published_copy(account_ids, per_platform: int = 5, db_path: str = DB_PATH) -> List[dict]:
    """The latest posts these accounts published, newest first, each piece of copy once.

    The owner's own published words are the best sample of how they sound. The
    same copy sent to several platforms counts once.
    """
    ids = [int(i) for i in account_ids]
    if not ids:
        return []
    marks = ", ".join("?" for _ in ids)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT s.platform, COALESCE(p.content, a.content) AS content,
                   COALESCE(s.posted_at, s.scheduled_for) AS posted_at
            FROM scheduled_posts s
            LEFT JOIN standalone_posts p ON p.id = s.standalone_post_id
            LEFT JOIN social_posts a ON a.id = s.social_post_id
            WHERE s.status = 'posted' AND s.account_id IN ({marks})
            ORDER BY posted_at DESC LIMIT 200
            """, ids).fetchall()
    found, seen, counts = [], set(), {}
    for row in rows:
        text = (row["content"] or "").strip()
        if not text or text in seen or counts.get(row["platform"], 0) >= per_platform:
            continue
        seen.add(text)
        counts[row["platform"]] = counts.get(row["platform"], 0) + 1
        found.append(dict(row, content=text))
    return found


# --- Results: how published posts did ---
#
# scheduled_posts doubles as the posting history, so a result hangs off its row.
# platform_post_id is the platform's own id for the post: NULL means nobody has
# looked for it yet, '' means it was looked for and is not there (deleted, or
# posted from another login).
#
# post_metrics holds one row per reading. A number the platform did not give is
# NULL, never 0: "no views reported" and "nobody saw it" are different answers.

METRIC_FIELDS = ("views", "likes", "comments", "shares", "saves", "clicks")


def _init_results_tables(conn) -> None:
    """Create the results table and the post id column. Safe to repeat."""
    columns = [row[1] for row in conn.execute("PRAGMA table_info(scheduled_posts)")]
    if "platform_post_id" not in columns:
        conn.execute("ALTER TABLE scheduled_posts ADD COLUMN platform_post_id TEXT")
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS post_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scheduled_post_id INTEGER NOT NULL,
            taken_at TEXT NOT NULL,
            hours_after REAL NOT NULL,
            {", ".join(f"{name} INTEGER" for name in METRIC_FIELDS)},
            raw TEXT,
            note TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_post_metrics_post "
                 "ON post_metrics(scheduled_post_id, hours_after)")


def add_post_metrics(scheduled_post_id: int, hours_after: float, metrics: dict | None = None,
                     raw: dict | None = None, note: str | None = None,
                     db_path: str = DB_PATH) -> int:
    """Store one reading. ``note`` 'gone' says the post is no longer there to read."""
    metrics = metrics or {}
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            f"INSERT INTO post_metrics (scheduled_post_id, taken_at, hours_after, "
            f"{', '.join(METRIC_FIELDS)}, raw, note) "
            f"VALUES (?, ?, ?, {', '.join('?' for _ in METRIC_FIELDS)}, ?, ?)",
            (scheduled_post_id, datetime.utcnow().isoformat(timespec="seconds"), hours_after,
             *(metrics.get(name) for name in METRIC_FIELDS), json.dumps(raw) if raw else None, note))
        conn.commit()
        return cur.lastrowid


def list_published_posts(platform: str | None = None, measured: bool = False,
                         db_path: str = DB_PATH) -> List[dict]:
    """Every published post, newest first, with its latest reading.

    With ``measured`` the reading is the latest one that has views, and posts
    with none are left out. Without it the reading is simply the latest, which
    is what decides whether another is due.
    """
    reading = "views IS NOT NULL" if measured else "1"
    sql = f"""
        SELECT s.id, s.platform, s.account_id, s.posted_at, s.linkedin_post_urn AS link,
               s.platform_post_id, s.standalone_post_id,
               COALESCE(p.content, a.content) AS content,
               COALESCE(p.image_url, a.image_url) AS image_url,
               p.video_url, p.ig_post_type,
               m.hours_after, m.taken_at, m.note, {", ".join(f"m.{f}" for f in METRIC_FIELDS)}
        FROM scheduled_posts s
        LEFT JOIN standalone_posts p ON p.id = s.standalone_post_id
        LEFT JOIN social_posts a ON a.id = s.social_post_id
        {"" if measured else "LEFT "}JOIN post_metrics m ON m.id = (
            SELECT id FROM post_metrics
            WHERE scheduled_post_id = s.id AND {reading}
            ORDER BY hours_after DESC, id DESC LIMIT 1)
        WHERE s.status = 'posted' AND s.posted_at IS NOT NULL
        {"AND s.platform = ?" if platform else ""}
        ORDER BY s.posted_at DESC, s.id DESC
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql, (platform,) if platform else ())]


def set_platform_post_ids(ids: Dict[int, str], db_path: str = DB_PATH) -> None:
    """Record the platform's id for published posts: ``{scheduled post id: platform id}``."""
    with sqlite3.connect(db_path) as conn:
        conn.executemany("UPDATE scheduled_posts SET platform_post_id = ? WHERE id = ?",
                         [(value, key) for key, value in ids.items()])
        conn.commit()


def get_app_setting(key: str, default=None, db_path: str = DB_PATH):
    """A JSON value kept in schedule_settings, or ``default``."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT setting_value FROM schedule_settings WHERE setting_key = ?",
                           (key,)).fetchone()
    return _json_or(row[0], default) if row else default


def set_app_setting(key: str, value, db_path: str = DB_PATH) -> None:
    """Keep a JSON value in schedule_settings."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO schedule_settings (setting_key, setting_value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value, "
            "updated_at = excluded.updated_at", (key, json.dumps(value), now))
        conn.commit()


# --- The month plan: strategies and planned posts ---
#
# A strategy says what a brand posts about and how much. It holds nothing the
# brand already says (who it talks to, what its posts are for).
#
# A planned post is one platform's version of an idea. Rows that share idea_id
# are the same idea on several platforms, written together and approved together.
# Its words live here, not in standalone_posts, until it is approved, so nothing
# on Compose can queue it before then:
#
#     idea -> draft -> approved (then it is a scheduled post) or skipped
#
# planned_for is local time, like scheduled_posts.scheduled_for. An idea or a
# draft holds its time against the ordinary queue (get_next_available_slot).

_STRATEGY_JSON = {"pillars": list, "mix": dict}
_PLANNED_UPDATABLE = {"planned_for", "topic", "content", "image_url", "slides", "graphic", "status", "error", "attempts",
                      "tried_at", "standalone_post_id", "scheduled_post_id"}


def _init_plan_tables(conn) -> None:
    """Create the plan tables and the pinned column. Safe to repeat."""
    columns = [row[1] for row in conn.execute("PRAGMA table_info(scheduled_posts)")]
    if "pinned" not in columns:
        conn.execute("ALTER TABLE scheduled_posts ADD COLUMN pinned INTEGER DEFAULT 0")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS strategies (
            brand_id INTEGER PRIMARY KEY,
            pillars TEXT,
            keywords TEXT,
            mix TEXT,
            tone TEXT,
            max_cost_usd REAL,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS planned_posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            idea_id INTEGER NOT NULL,
            brand_id INTEGER NOT NULL,
            platform TEXT NOT NULL,
            account_id INTEGER,
            planned_for TEXT NOT NULL,
            format TEXT NOT NULL,
            pillar TEXT,
            topic TEXT,
            content TEXT,
            image_url TEXT,
            status TEXT NOT NULL DEFAULT 'idea',
            error TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            tried_at TEXT,
            standalone_post_id INTEGER,
            scheduled_post_id INTEGER,
            created_at TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_planned_posts_time ON planned_posts(platform, planned_for)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_planned_posts_idea ON planned_posts(idea_id)")


def get_strategy(brand_id: int, db_path: str = DB_PATH) -> Optional[dict]:
    """A brand's strategy, or None before one is saved."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM strategies WHERE brand_id = ?", (brand_id,)).fetchone()
    if row is None:
        return None
    strategy = dict(row)
    for key, kind in _STRATEGY_JSON.items():
        value = _json_or(strategy.get(key), None)
        strategy[key] = value if isinstance(value, kind) else kind()
    return strategy


def save_strategy(brand_id: int, pillars: list, keywords: str, mix: dict, tone: str,
                  max_cost_usd: float, db_path: str = DB_PATH) -> None:
    """Save a brand's strategy, replacing the one it had."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO strategies (brand_id, pillars, keywords, mix, tone, max_cost_usd, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (brand_id, json.dumps(pillars), keywords, json.dumps(mix), tone, max_cost_usd,
             datetime.utcnow().isoformat(timespec="seconds")))
        conn.commit()


def add_planned_ideas(ideas: List[dict], db_path: str = DB_PATH) -> List[int]:
    """Store ideas, all or none. Each is ``{brand_id, pillar, topic, posts: [{platform,
    account_id, planned_for, format}]}``. Returns their idea ids."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    made = []
    with sqlite3.connect(db_path) as conn:
        last = conn.execute("SELECT COALESCE(MAX(idea_id), 0) FROM planned_posts").fetchone()[0]
        for idea_id, idea in enumerate(ideas, start=last + 1):
            conn.executemany(
                "INSERT INTO planned_posts (idea_id, brand_id, platform, account_id, planned_for, format, "
                "pillar, topic, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(idea_id, idea["brand_id"], post["platform"], post["account_id"], post["planned_for"],
                  post["format"], idea["pillar"], idea["topic"], now) for post in idea["posts"]])
            made.append(idea_id)
        conn.commit()
    return made


def list_planned_posts(brand_id: int | None = None, date_from: str | None = None, date_to: str | None = None,
                       idea_id: int | None = None, db_path: str = DB_PATH) -> List[dict]:
    """Planned posts, earliest first, each with ``state``: where it really stands.

    ``state`` is the status until a post is approved. After that the queue knows
    better: 'approved' while it waits, 'posted' or 'failed' once it ran, and
    'skipped' when it was cancelled or deleted there. ``when`` is the time it is
    queued for, which the owner may have changed on the Schedule page.
    """
    sql = """
        SELECT p.*, s.status AS queue_status, COALESCE(s.scheduled_for, p.planned_for) AS "when"
        FROM planned_posts p LEFT JOIN scheduled_posts s ON s.id = p.scheduled_post_id
        WHERE 1 = 1
    """
    params: list = []
    for clause, value in (("p.brand_id = ?", brand_id), ("p.idea_id = ?", idea_id),
                          ('date("when") >= ?', date_from), ('date("when") <= ?', date_to)):
        if value is not None:
            sql += f" AND {clause}"
            params.append(value)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(row) for row in conn.execute(sql + ' ORDER BY "when", p.id', params)]
    waiting = {"pending": "approved", "posted": "posted", "failed": "failed"}
    for row in rows:
        row["state"] = waiting.get(row["queue_status"], "skipped") if row["status"] == "approved" else row["status"]
    return rows


def update_planned_post(planned_id: int, db_path: str = DB_PATH, only_if: str | None = None, **fields) -> bool:
    """Write the given columns. With ``only_if`` nothing changes unless the post still
    has that status. False when nothing was changed."""
    sets = [key for key in fields if key in _PLANNED_UPDATABLE]
    if not sets:
        return False
    sql = f"UPDATE planned_posts SET {', '.join(f'{key} = ?' for key in sets)} WHERE id = ?"
    params = [fields[key] for key in sets] + [planned_id]
    if only_if:
        sql += " AND status = ?"
        params.append(only_if)
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(sql, params)
        conn.commit()
        return cur.rowcount > 0


def clear_planned_posts(brand_id: int, date_from: str, date_to: str, db_path: str = DB_PATH) -> int:
    """Drop a brand's ideas and drafts between two dates. Approved posts stay. Returns how many ideas went."""
    where = "brand_id = ? AND status IN ('idea', 'draft') AND date(planned_for) BETWEEN ? AND ?"
    with sqlite3.connect(db_path) as conn:
        count = conn.execute(f"SELECT COUNT(DISTINCT idea_id) FROM planned_posts WHERE {where}",
                             (brand_id, date_from, date_to)).fetchone()[0]
        conn.execute(f"DELETE FROM planned_posts WHERE {where}", (brand_id, date_from, date_to))
        conn.commit()
    return count


# --- Videos: clips, captions and shapes ---
#
# A project is one video the owner brought and what is wanted from it. A clip is
# one stretch of it, or the whole of it for captions and shapes. The files are in a
# folder of their own (video_studio.FOLDER); a library video stays where it is.
#
# Work is done by one background worker, one thing at a time:
#
#     project  queued -> working -> ready, or failed with a reason
#     clip     draft -> queued -> working -> done, or failed with a reason
#
# "attempts" counts starts, so a video that takes the app down is not tried forever.

_VIDEO_UPDATABLE = {"name", "job", "brand_id", "path", "size_bytes", "duration", "width", "height", "info", "settings", "words",
                    "language", "status", "step", "progress", "error", "attempts"}
_CLIP_UPDATABLE = {"position", "first_word", "last_word", "start", "end", "title", "why", "post", "crop", "keep", "status",
                   "progress", "error", "attempts", "file", "made_with", "video_url", "url_for", "standalone_post_id"}
_VIDEO_JSON = {"settings": dict, "info": dict, "words": list}


def _init_video_tables(conn) -> None:
    """Create the video tables. Safe to repeat."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS video_projects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            folder TEXT NOT NULL,
            name TEXT NOT NULL,
            job TEXT NOT NULL,
            path TEXT,
            library_file_id INTEGER,
            brand_id INTEGER,
            size_bytes INTEGER,
            duration REAL,
            width INTEGER,
            height INTEGER,
            info TEXT,
            settings TEXT,
            words TEXT,
            language TEXT,
            status TEXT NOT NULL DEFAULT 'queued',
            step TEXT,
            progress REAL NOT NULL DEFAULT 0,
            error TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS video_clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER NOT NULL,
            position INTEGER NOT NULL DEFAULT 0,
            first_word INTEGER,
            last_word INTEGER,
            start REAL NOT NULL,
            "end" REAL NOT NULL,
            title TEXT,
            why TEXT,
            post TEXT,
            crop REAL NOT NULL DEFAULT 0.5,
            keep INTEGER NOT NULL DEFAULT 1,
            status TEXT NOT NULL DEFAULT 'draft',
            progress REAL NOT NULL DEFAULT 0,
            error TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            file TEXT,
            made_with TEXT,
            video_url TEXT,
            url_for TEXT,
            standalone_post_id INTEGER,
            updated_at TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_video_clips_project ON video_clips(project_id, position)")


def _video_row(row) -> dict:
    video = dict(row)
    for key, kind in _VIDEO_JSON.items():
        if key in video:
            value = _json_or(video[key], None)
            video[key] = value if isinstance(value, kind) else None if key == "words" else kind()
    return video


def _video_update(table: str, allowed: set, row_id: int, only_if: str | None, fields: dict, db_path: str) -> bool:
    sets = {key: json.dumps(value) if key in _VIDEO_JSON and value is not None else value
            for key, value in fields.items() if key in allowed}
    if not sets:
        return False
    sets["updated_at"] = datetime.utcnow().isoformat(timespec="seconds")
    sql = f"UPDATE {table} SET " + ", ".join(f'"{key}" = ?' for key in sets) + " WHERE id = ?"
    params = [*sets.values(), row_id]
    if only_if:
        sql += " AND status = ?"
        params.append(only_if)
    with sqlite3.connect(db_path) as conn:
        changed = conn.execute(sql, params).rowcount > 0
        conn.commit()
    return changed


def add_video_project(folder: str, name: str, job: str, settings: dict, path: str | None = None, library_file_id: int | None = None,
                      brand_id: int | None = None, size_bytes: int | None = None, db_path: str = DB_PATH) -> int:
    """Take on a video. The worker starts on it when it is next free."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO video_projects (folder, name, job, settings, path, library_file_id, brand_id, size_bytes, "
            "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (folder, name, job, json.dumps(settings), path, library_file_id, brand_id, size_bytes, now, now))
        conn.commit()
        return cur.lastrowid


def get_video_project(project_id: int, db_path: str = DB_PATH) -> Optional[dict]:
    """A project with its words and settings read, or None."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM video_projects WHERE id = ?", (project_id,)).fetchone()
    return _video_row(row) if row else None


def video_project_status(project_id: int, db_path: str = DB_PATH) -> Optional[str]:
    """Just the status, asked often while a video is being worked on. None once it was deleted."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT status FROM video_projects WHERE id = ?", (project_id,)).fetchone()
    return row[0] if row else None


def list_video_projects(db_path: str = DB_PATH) -> List[dict]:
    """Every project, newest first, without its words but with ``clips`` and ``made`` counted."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT p.id, p.folder, p.name, p.job, p.path, p.library_file_id, p.brand_id, p.size_bytes, p.duration, p.status, "
            "p.step, p.progress, p.error, p.created_at, COUNT(c.id) AS clips, "
            "COALESCE(SUM(c.status = 'done'), 0) AS made, COALESCE(SUM(c.status IN ('queued', 'working')), 0) AS making, "
            "COALESCE(SUM(c.standalone_post_id IS NOT NULL), 0) AS added "
            "FROM video_projects p LEFT JOIN video_clips c ON c.project_id = p.id GROUP BY p.id ORDER BY p.id DESC").fetchall()
    return [dict(row) for row in rows]


def update_video_project(project_id: int, db_path: str = DB_PATH, only_if: str | None = None, **fields) -> bool:
    """Write the given columns; with ``only_if``, only while the project has that status."""
    return _video_update("video_projects", _VIDEO_UPDATABLE, project_id, only_if, fields, db_path)


def delete_video_project(project_id: int, db_path: str = DB_PATH) -> None:
    """Forget a project and its clips. Drafts already in Compose stay."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM video_clips WHERE project_id = ?", (project_id,))
        conn.execute("DELETE FROM video_projects WHERE id = ?", (project_id,))
        conn.commit()


def add_video_clips(project_id: int, clips: List[dict], db_path: str = DB_PATH) -> List[int]:
    """Add clips after the ones a project has, all or none."""
    now = datetime.utcnow().isoformat(timespec="seconds")
    made = []
    with sqlite3.connect(db_path) as conn:
        last = conn.execute("SELECT COALESCE(MAX(position), 0) FROM video_clips WHERE project_id = ?", (project_id,)).fetchone()[0]
        for position, clip in enumerate(clips, start=last + 1):
            made.append(conn.execute(
                'INSERT INTO video_clips (project_id, position, first_word, last_word, start, "end", title, why, post, updated_at) '
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (project_id, position, clip.get("first_word"), clip.get("last_word"), clip["start"], clip["end"],
                 clip.get("title"), clip.get("why"), clip.get("post"), now)).lastrowid)
        conn.commit()
    return made


def list_video_clips(project_id: int, db_path: str = DB_PATH) -> List[dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(
            "SELECT * FROM video_clips WHERE project_id = ? ORDER BY position, id", (project_id,))]


def get_video_clip(clip_id: int, db_path: str = DB_PATH) -> Optional[dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM video_clips WHERE id = ?", (clip_id,)).fetchone()
    return dict(row) if row else None


def update_video_clip(clip_id: int, db_path: str = DB_PATH, only_if: str | None = None, **fields) -> bool:
    """Write the given columns; with ``only_if``, only while the clip has that status."""
    return _video_update("video_clips", _CLIP_UPDATABLE, clip_id, only_if, fields, db_path)


def delete_video_clip(clip_id: int, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM video_clips WHERE id = ?", (clip_id,))
        conn.commit()


def claim_video_work(db_path: str = DB_PATH) -> Optional[tuple]:
    """Take the next thing to do: ``("project" or "clip", id, attempts)``, or None.

    A video is made ready before any clip of another is rendered, because someone is
    waiting to see its moments. Taking it counts as an attempt, in the same step.
    """
    with sqlite3.connect(db_path, timeout=20) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        found = None
        for kind, table in (("project", "video_projects"), ("clip", "video_clips")):
            row = conn.execute(f"SELECT id, attempts FROM {table} WHERE status = 'queued' ORDER BY id LIMIT 1").fetchone()
            if row:
                conn.execute(f"UPDATE {table} SET status = 'working', attempts = attempts + 1 WHERE id = ?", (row[0],))
                found = (kind, row[0], row[1] + 1)
                break
        conn.execute("COMMIT")
    return found


def resume_video_work(db_path: str = DB_PATH) -> int:
    """Put back what was being worked on when the app stopped. Returns how many things."""
    with sqlite3.connect(db_path) as conn:
        count = sum(conn.execute(f"UPDATE {table} SET status = 'queued' WHERE status = 'working'").rowcount
                    for table in ("video_projects", "video_clips"))
        conn.commit()
    return count


# --- TikTok by hand-off: videos waiting on the owner's phone ---


def _init_handoff_table(conn) -> None:
    """Create the hand-off table. Safe to repeat."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tiktok_handoffs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file TEXT,
            size_bytes INTEGER,
            title TEXT,
            text TEXT NOT NULL,
            standalone_post_id INTEGER,
            clip_id INTEGER,
            status TEXT NOT NULL DEFAULT 'waiting',
            created_at TEXT,
            posted_at TEXT
        )
        """
    )


def add_handoff(file: str, size_bytes: int, title: str, text: str, post_id: int | None, clip_id: int | None,
                db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO tiktok_handoffs (file, size_bytes, title, text, standalone_post_id, clip_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (file, size_bytes, title, text, post_id, clip_id, datetime.utcnow().isoformat(timespec="seconds")))
        conn.commit()
        return cur.lastrowid


def list_handoffs(status: str | None = None, older_than_days: int | None = None, limit: int = 200, db_path: str = DB_PATH) -> List[dict]:
    """Hand-offs, the oldest waiting first and the latest posted first."""
    sql, params = "SELECT * FROM tiktok_handoffs WHERE 1 = 1", []
    if status:
        sql += " AND status = ?"
        params.append(status)
    if older_than_days is not None:
        sql += " AND posted_at < ?"
        params.append((datetime.utcnow() - timedelta(days=older_than_days)).isoformat(timespec="seconds"))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(sql + " ORDER BY posted_at DESC, id LIMIT ?", (*params, limit))]


def get_handoff(handoff_id: int, db_path: str = DB_PATH) -> Optional[dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM tiktok_handoffs WHERE id = ?", (handoff_id,)).fetchone()
    return dict(row) if row else None


def set_handoff_status(handoff_id: int, status: str, db_path: str = DB_PATH) -> None:
    posted = datetime.utcnow().isoformat(timespec="seconds") if status == "posted" else None
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE tiktok_handoffs SET status = ?, posted_at = ? WHERE id = ?", (status, posted, handoff_id))
        conn.commit()


def forget_handoff_file(handoff_id: int, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE tiktok_handoffs SET file = NULL WHERE id = ?", (handoff_id,))
        conn.commit()


def delete_handoff(handoff_id: int, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM tiktok_handoffs WHERE id = ?", (handoff_id,))
        conn.commit()


def tiktok_for_posts(post_ids: Iterable[int], db_path: str = DB_PATH) -> dict:
    """The latest hand-off of each saved post that has one: ``{post id: {id, status}}``."""
    ids = [int(post_id) for post_id in post_ids]
    if not ids:
        return {}
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(f"SELECT standalone_post_id, id, status FROM tiktok_handoffs WHERE standalone_post_id IN ({','.join('?' * len(ids))}) "
                            "ORDER BY id", ids).fetchall()
    return {post_id: {"id": handoff_id, "status": status} for post_id, handoff_id, status in rows}


def find_clip_by_video_url(video_url: str, db_path: str = DB_PATH) -> Optional[dict]:
    """The finished clip that was uploaded to an address, or None."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM video_clips WHERE video_url = ? ORDER BY id DESC LIMIT 1", (video_url,)).fetchone()
    return dict(row) if row else None


# =============================================================================
# Publishing once, and the assistant's switches (see docs/mcp/PLAN.md)
# =============================================================================
#
# A target is one piece of saved copy on one account. It is claimed here before
# the platform is called, so a second press, a retry after no answer and the
# schedule worker cannot send the same post twice. started_at is local time,
# like scheduled_posts.scheduled_for, because the daily ceiling counts local days.

ASSISTANT_SWITCHES = ("can_schedule", "can_publish", "can_delete", "can_spend", "can_message", "paused")
ASSISTANT_DAILY_CAP = 20
PUBLISH_STALE_HOURS = 3         # longer than any upload takes: the process that held it is gone
UNCONFIRMED_NOTE = ("Insights never heard back about this one, so it may already be posted. "
                    "Look on {platform} before you try again.")


_SHOWN_AS = {"twitter": "X", "linkedin": "LinkedIn"}


def _init_assistant_tables(conn) -> None:
    """Create the publish claims, the previews and the settings. Safe to repeat."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS publish_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target TEXT NOT NULL,
            platform TEXT NOT NULL,
            account_id INTEGER,
            standalone_post_id INTEGER,
            social_post_id INTEGER,
            article_id INTEGER,
            scheduled_post_id INTEGER,
            actor TEXT NOT NULL,
            preview_code TEXT,
            state TEXT NOT NULL DEFAULT 'begun',
            started_at TEXT NOT NULL,
            finished_at TEXT,
            permalink TEXT,
            error TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_publish_attempts_target ON publish_attempts (target, state)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS assistant_previews (
            code TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            digest TEXT NOT NULL,
            created_at REAL NOT NULL,
            used_at REAL,
            outcome TEXT
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS assistant_settings (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            user_id INTEGER,
            can_schedule INTEGER NOT NULL DEFAULT 1,
            can_publish INTEGER NOT NULL DEFAULT 1,
            paused INTEGER NOT NULL DEFAULT 0,
            daily_cap INTEGER NOT NULL DEFAULT {ASSISTANT_DAILY_CAP},
            last_seen TEXT,
            last_client TEXT
        )
        """
    )
    have = {row[1] for row in conn.execute("PRAGMA table_info(assistant_settings)")}
    # Messages to people start off: a stranger's words reach the same assistant that could answer them.
    for name, starts in (("can_delete", 1), ("can_spend", 1), ("can_message", 0)):
        if name not in have:
            conn.execute(f"ALTER TABLE assistant_settings ADD COLUMN {name} INTEGER NOT NULL DEFAULT {starts}")
    conn.execute("INSERT OR IGNORE INTO assistant_settings (id) VALUES (1)")


def get_assistant_settings(db_path: str = DB_PATH) -> dict:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = dict(conn.execute("SELECT * FROM assistant_settings WHERE id = 1").fetchone())
    for name in ASSISTANT_SWITCHES:
        row[name] = bool(row[name])
    return row


def save_assistant_settings(db_path: str = DB_PATH, **fields) -> None:
    allowed = {*ASSISTANT_SWITCHES, "user_id", "daily_cap", "last_seen", "last_client"}
    unknown = set(fields) - allowed
    if unknown or not fields:
        raise ValueError(f"not an assistant setting: {sorted(unknown)}")
    with sqlite3.connect(db_path) as conn:
        conn.execute(f"UPDATE assistant_settings SET {', '.join(f'{name} = ?' for name in fields)} WHERE id = 1",
                     [int(v) if isinstance(v, bool) else v for v in fields.values()])
        conn.commit()


def publish_target(platform: str, account_id, standalone_post_id=None, social_post_id=None, article_id=None) -> str:
    """What one publish is a publish of: the saved copy, and where it goes."""
    what = (f"standalone:{standalone_post_id}" if standalone_post_id else
            f"social:{social_post_id}" if social_post_id else f"article:{article_id}")
    return f"{what}:{platform}:{account_id or 0}"


def _already_out(conn, target, platform, account_id, standalone_post_id, social_post_id, article_id) -> str | None:
    """'posted', 'unknown' or None: whether this target went out, or may have."""
    last = conn.execute(
        "SELECT state FROM publish_attempts WHERE target = ? AND state IN ('posted', 'unknown') "
        "ORDER BY state = 'posted' DESC, id DESC LIMIT 1", (target,)).fetchone()
    if last:
        return last[0]
    # Posts from before claims were kept are only in the queue's history.
    column, value = (("standalone_post_id", standalone_post_id) if standalone_post_id else
                     ("social_post_id", social_post_id) if social_post_id else ("article_id", article_id))
    extra = " AND post_type = 'article'" if column == "article_id" else ""
    found = conn.execute(
        f"SELECT 1 FROM scheduled_posts WHERE {column} = ? AND platform = ? AND status = 'posted' "
        f"AND COALESCE(account_id, 0) IN (0, ?){extra} LIMIT 1", (value, platform, account_id or 0)).fetchone()
    return "posted" if found else None


def already_out(platform: str, account_id, standalone_post_id=None, social_post_id=None, article_id=None,
                db_path: str = DB_PATH) -> str | None:
    target = publish_target(platform, account_id, standalone_post_id, social_post_id, article_id)
    with sqlite3.connect(db_path) as conn:
        return _already_out(conn, target, platform, account_id, standalone_post_id, social_post_id, article_id)


def _published_today(conn) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM publish_attempts WHERE actor = 'assistant' AND state != 'failed' AND started_at >= ?",
        (datetime.now().strftime("%Y-%m-%d"),)).fetchone()[0]


def assistant_published_today(db_path: str = DB_PATH) -> int:
    with sqlite3.connect(db_path) as conn:
        return _published_today(conn)


def begin_publish(platform: str, account_id, *, actor: str, standalone_post_id=None, social_post_id=None,
                  article_id=None, scheduled_post_id=None, seen_status: str | None = None, repeat: bool = True,
                  preview_code: str | None = None, db_path: str = DB_PATH) -> tuple[int | None, str | None]:
    """Claim a target before its platform is called: ``(attempt id, why not)``, one of them None.

    Decided in one ``BEGIN IMMEDIATE`` transaction, so two callers can never both
    be told yes. The reasons are ``running`` (being posted right now), ``gone``
    (the queue entry is no longer as the caller saw it), ``unknown`` (it may be
    out already) and ``posted`` (it is), and ``cap`` (the assistant's day is full).
    ``repeat=False`` is what refuses the last but one: a person may post a thing
    again, an assistant has to have been told to.
    """
    target = publish_target(platform, account_id, standalone_post_id, social_post_id, article_id)
    now = datetime.now()
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=30)
    try:
        conn.execute("BEGIN IMMEDIATE")

        def refuse(reason):
            conn.execute("ROLLBACK")
            return None, reason

        conn.execute("UPDATE publish_attempts SET state = 'unknown', finished_at = ? WHERE target = ? "
                     "AND state = 'begun' AND started_at < ?",
                     (now.isoformat(timespec="seconds"), target,
                      (now - timedelta(hours=PUBLISH_STALE_HOURS)).isoformat(timespec="seconds")))
        if conn.execute("SELECT 1 FROM publish_attempts WHERE target = ? AND state = 'begun'", (target,)).fetchone():
            return refuse("running")
        if scheduled_post_id:
            row = conn.execute("SELECT status FROM scheduled_posts WHERE id = ?", (scheduled_post_id,)).fetchone()
            if not row or (seen_status and row[0] != seen_status):
                return refuse("gone")
            if actor == "schedule":
                last = conn.execute("SELECT state FROM publish_attempts WHERE scheduled_post_id = ? "
                                    "ORDER BY id DESC LIMIT 1", (scheduled_post_id,)).fetchone()
                if last and last[0] == "unknown":
                    return refuse("unknown")
        if not repeat:
            out = _already_out(conn, target, platform, account_id, standalone_post_id, social_post_id, article_id)
            if out:
                return refuse(out)
        if actor == "assistant":
            cap = conn.execute("SELECT daily_cap FROM assistant_settings WHERE id = 1").fetchone()
            if cap and _published_today(conn) >= cap[0]:
                return refuse("cap")
        cur = conn.execute(
            "INSERT INTO publish_attempts (target, platform, account_id, standalone_post_id, social_post_id, "
            "article_id, scheduled_post_id, actor, preview_code, started_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (target, platform, account_id, standalone_post_id, social_post_id, article_id, scheduled_post_id,
             actor, preview_code, now.isoformat(timespec="seconds")))
        conn.execute("COMMIT")
        return cur.lastrowid, None
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def finish_publish(attempt_id: int, state: str, permalink: str | None = None, error: str | None = None,
                   db_path: str = DB_PATH) -> None:
    """Record what became of a claim: ``posted``, ``failed`` or ``unknown``."""
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute("UPDATE publish_attempts SET state = ?, finished_at = ?, permalink = ?, error = ? WHERE id = ?",
                     (state, datetime.now().isoformat(timespec="seconds"), permalink,
                      str(error)[:500] if error else None, attempt_id))
        conn.commit()


def recover_publish_attempts(db_path: str = DB_PATH) -> int:
    """At startup: what was being posted when Insights stopped may or may not be out.

    Nobody can tell from here, so its queue entry is marked failed with that
    said, instead of being sent again. YouTube is left alone: its uploads keep
    their own place and continue from it.
    """
    with sqlite3.connect(db_path, timeout=30) as conn:
        rows = conn.execute("SELECT id, platform, scheduled_post_id FROM publish_attempts WHERE state = 'begun'").fetchall()
        for attempt_id, platform, scheduled_id in rows:
            state = "failed" if platform == "youtube" else "unknown"
            conn.execute("UPDATE publish_attempts SET state = ?, finished_at = ?, error = ? WHERE id = ?",
                         (state, datetime.now().isoformat(timespec="seconds"), "Insights stopped while this was being posted.",
                          attempt_id))
            if scheduled_id and state == "unknown":
                conn.execute("UPDATE scheduled_posts SET status = 'failed', error_message = ? WHERE id = ? AND status = 'pending'",
                             (UNCONFIRMED_NOTE.format(platform=_SHOWN_AS.get(platform, platform.capitalize())),
                              scheduled_id))
        conn.commit()
    return len(rows)


def list_publish_attempts(*, standalone_post_ids=None, preview_code: str | None = None, limit: int = 50,
                          db_path: str = DB_PATH) -> List[dict]:
    where, params = ["1=1"], []
    if standalone_post_ids is not None:
        ids = list(standalone_post_ids) or [0]
        where.append(f"standalone_post_id IN ({','.join('?' * len(ids))})")
        params += ids
    if preview_code is not None:
        where.append("preview_code = ?")
        params.append(preview_code)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            f"SELECT * FROM publish_attempts WHERE {' AND '.join(where)} ORDER BY id DESC LIMIT ?", (*params, limit))]


def pending_entry_for(platform: str, account_id, standalone_post_id=None, social_post_id=None, db_path: str = DB_PATH) -> Optional[int]:
    """The earliest queue entry waiting to send this very post to this very account."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            f"SELECT id FROM scheduled_posts WHERE {'standalone_post_id' if standalone_post_id else 'social_post_id'} = ? "
            "AND platform = ? AND status = 'pending' "
            "AND COALESCE(account_id, 0) IN (0, ?) ORDER BY scheduled_for, id LIMIT 1",
            (standalone_post_id or social_post_id, platform, account_id or 0)).fetchone()
    return row[0] if row else None


def save_preview(code: str, payload: dict, digest: str, now: float, db_path: str = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM assistant_previews WHERE created_at < ?", (now - 30 * 86400,))
        conn.execute("INSERT INTO assistant_previews (code, payload, digest, created_at) VALUES (?, ?, ?, ?)",
                     (code, json.dumps(payload), digest, now))
        conn.commit()


def get_preview(code: str, db_path: str = DB_PATH) -> Optional[dict]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM assistant_previews WHERE code = ?", (code,)).fetchone()
    return {**dict(row), "payload": json.loads(row["payload"]),
            "outcome": json.loads(row["outcome"]) if row["outcome"] else None} if row else None


def use_preview(code: str, now: float, db_path: str = DB_PATH) -> bool:
    """Spend a preview's code. False when it already was."""
    with sqlite3.connect(db_path, timeout=30) as conn:
        cur = conn.execute("UPDATE assistant_previews SET used_at = ? WHERE code = ? AND used_at IS NULL", (now, code))
        conn.commit()
        return cur.rowcount == 1


def finish_preview(code: str, outcome: dict, db_path: str = DB_PATH) -> None:
    """Keep what a code led to, for whoever asks with it again."""
    with sqlite3.connect(db_path, timeout=30) as conn:
        conn.execute("UPDATE assistant_previews SET outcome = ? WHERE code = ?", (json.dumps(outcome), code))
        conn.commit()


def unsettled_publishes(days: int = 7, db_path: str = DB_PATH) -> List[dict]:
    """Recent publishes nobody heard back about, and nobody has tried again since."""
    since = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            "SELECT * FROM publish_attempts a WHERE state = 'unknown' AND started_at >= ? AND NOT EXISTS "
            "(SELECT 1 FROM publish_attempts b WHERE b.target = a.target AND b.id > a.id) ORDER BY id DESC LIMIT 20", (since,))]


def set_schedule_time(scheduled_ids: Iterable[int], scheduled_for: str, pinned: bool, db_path: str = DB_PATH) -> List[int]:
    """Give waiting entries a time, and say whether it is theirs to keep. Returns the ids that were still waiting."""
    done = []
    with sqlite3.connect(db_path) as conn:
        for scheduled_id in scheduled_ids:
            cur = conn.execute("UPDATE scheduled_posts SET scheduled_for = ?, pinned = ? WHERE id = ? AND status = 'pending'",
                               (scheduled_for, 1 if pinned else 0, scheduled_id))
            if cur.rowcount:
                done.append(scheduled_id)
        conn.commit()
    return done
