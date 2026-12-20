"""Carry a gateway-verified Media source through one canonical API admission."""
import hashlib
import json
import re
import time

from agent.chat_location import UUID
from agent.media_request_action import NATIVE_UUID
from persistence.core.errors import AuthorityRefusal


def media_session_scope(subject, chat_id):
    return hashlib.sha256(json.dumps([subject, chat_id]).encode()).hexdigest()[:32]


def admitted_edit(turn):
    """Select only the fields the native edit prelude needs, after HTTP verification."""
    edit = turn['verified_edit']
    return {
        'subject': turn['subject'], 'chat_id': turn['chat_id'], 'message_id': turn['message_id'],
        'user_message_id': turn['user_message_id'], 'artifact_id': edit['artifact_id'],
        'prompt_sha256': edit['prompt_sha256'], 'expires_at': min(turn['expires_at'], edit['exp']),
    }


def restore_edit(binding, *, profile, session_id, prompt, principal_id):
    """An admitted selection belongs only to its original Media session, prompt and lifetime."""
    fields = {'subject', 'chat_id', 'message_id', 'user_message_id', 'artifact_id', 'prompt_sha256', 'expires_at'}
    if (principal_id != 'api' or profile != 'media' or not isinstance(binding, dict)
            or set(binding) != fields or not isinstance(prompt, str)):
        raise AuthorityRefusal('permission_denied')
    subject = binding['subject']
    expires = binding['expires_at']
    now = time.time()
    if (not isinstance(subject, str) or not 0 < len(subject) <= 128
            or any(not isinstance(binding[k], str) or not UUID.fullmatch(binding[k])
                   for k in ('chat_id', 'message_id', 'user_message_id'))
            or not isinstance(binding['artifact_id'], str)
            or not re.fullmatch(NATIVE_UUID + r':[0-9]+', binding['artifact_id'])
            or session_id != 'owui-media-' + media_session_scope(subject, binding['chat_id'])
            or hashlib.sha256(prompt.encode()).hexdigest() != binding['prompt_sha256']
            or type(expires) not in (int, float) or not now < expires <= now + 45):
        raise AuthorityRefusal('permission_denied')
    return {
        'profile': 'media', 'subject': subject, 'chat_id': binding['chat_id'],
        'message_id': binding['message_id'], 'user_message_id': binding['user_message_id'],
        'expires_at': expires,
        'verified_edit': {
            'artifact_id': binding['artifact_id'], 'prompt_sha256': binding['prompt_sha256'], 'exp': expires,
        },
    }
