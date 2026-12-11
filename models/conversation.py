"""
Conversation management utilities: token estimation, message summarization, and API response handling.
"""
import logging
from typing import Dict, List, Optional

from utils.llm_backoff import chat_completions_create

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text (conservative: ~2.5 characters per token).
    Uses a conservative estimate so we truncate prompts more aggressively and
    avoid sending prompts that leave no room for completion (empty response, finish_reason=length).
    
    Args:
        text: Text to estimate tokens for
    
    Returns:
        Estimated token count
    """
    if not text:
        return 0
    # Conservative: 2.5 chars per token (many tokenizers use ~2 for structured/JSON text)
    return int(len(text) / 2.5)


def estimate_messages_tokens(messages: List[Dict]) -> int:
    """
    Estimate total token count for messages list.
    
    Args:
        messages: List of message dictionaries
    
    Returns:
        Estimated total token count
    """
    total = 0
    for msg in messages:
        content = msg.get('content', '')
        if content:
            total += estimate_tokens(content)
        total += 5
    return total


def summarize_conversation_history(client, messages: List[Dict], model_name: str, 
                                   temperature: float, max_tokens: int) -> Optional[str]:
    """
    Summarize conversation history to reduce token usage.
    
    Args:
        client: OpenAI client
        messages: List of conversation messages
        model_name: Model name
        temperature: Temperature setting
        max_tokens: Max tokens for summary request
    
    Returns:
        Summary string, or None if failed
    """
    if len(messages) <= 3:
        # Don't summarize if conversation is short
        return None
    
    # Keep system message and last 2 messages, summarize the rest
    system_msg = messages[0] if messages[0].get('role') == 'system' else None
    messages_to_summarize = messages[1:-2] if system_msg else messages[:-2]
    
    if not messages_to_summarize:
        return None
    
    # Build summary request
    conversation_text = "\n\n".join([
        f"{msg.get('role', 'unknown')}: {msg.get('content', '')[:500]}"
        for msg in messages_to_summarize
    ])
    
    summary_prompt = f"""Please provide a concise summary of the following conversation history. Focus on:
1. Key decisions or agreements made
2. Important context or data mentioned
3. Any errors or issues that were discussed
4. The current state of the conversation

Conversation history:
{conversation_text[:3000]}  # Limit to avoid too long summary request

Provide a brief summary (2-3 sentences):"""
    
    try:
        summary_messages = [
            {"role": "system", "content": "You are a helpful assistant that summarizes conversations concisely."},
            {"role": "user", "content": summary_prompt}
        ]
        
        summary_max_tokens = min(max_tokens, 500)  # Increased from 200 to 500
        
        summary_response = chat_completions_create(
            client,
            model=model_name,
            messages=summary_messages,
            temperature=temperature,
            max_tokens=summary_max_tokens,
            timeout=60.0,
            max_retries=8,
            base_delay_sec=3.0,
        )
        
        if summary_response and summary_response.choices:
            summary = summary_response.choices[0].message.content
            if summary:
                logger.info(f"Summarized {len(messages_to_summarize)} messages into summary (length: {len(summary)})")
                return summary.strip()
    except Exception as e:
        logger.warning(f"Failed to summarize conversation history: {e}")
    
    return None


def check_and_summarize_if_needed(client, messages: List[Dict], model_name: str,
                                  temperature: float, max_tokens: int, 
                                  max_context_tokens: int = None) -> List[Dict]:
    """
    Check if messages exceed token limit and summarize if needed.
    
    Args:
        client: OpenAI client
        messages: List of conversation messages
        model_name: Model name
        temperature: Temperature setting
        max_tokens: Max tokens for response
        max_context_tokens: Maximum tokens for context (default: max_tokens * 0.7)
    
    Returns:
        Updated messages list (potentially with summarized history)
    """
    if max_context_tokens is None:
        # Reserve 30% of max_tokens for response
        max_context_tokens = int(max_tokens * 0.7)
    
    estimated_tokens = estimate_messages_tokens(messages)
    
    if estimated_tokens <= max_context_tokens:
        return messages
    
    logger.warning(f"Messages exceed token limit: {estimated_tokens} > {max_context_tokens}. Summarizing history...")
    
    # Try to summarize
    summary = summarize_conversation_history(client, messages, model_name, temperature, max_tokens)
    
    if summary:
        # Rebuild messages with summary
        new_messages = []
        
        # Keep system message
        if messages[0].get('role') == 'system':
            new_messages.append(messages[0])
        
        # Add summary as a user message
        new_messages.append({
            "role": "user",
            "content": f"[Previous conversation summary]: {summary}"
        })
        
        # Keep recent messages (last 2-3)
        new_messages.extend(messages[-2:])
        
        new_estimated = estimate_messages_tokens(new_messages)
        logger.info(f"After summarization: {new_estimated} tokens (reduced from {estimated_tokens})")
    
        if new_estimated > max_context_tokens:
            logger.warning(f"After summarization, messages still exceed limit: {new_estimated} > {max_context_tokens}. Applying aggressive compression...")
            # More aggressive: keep only system + summary + last 1 message
            if len(new_messages) > 2:
                new_messages = [new_messages[0], new_messages[1], new_messages[-1]]
                new_estimated = estimate_messages_tokens(new_messages)
                logger.info(f"After aggressive compression: {new_estimated} tokens")
            
            # If still exceeds, truncate the last message content
            if new_estimated > max_context_tokens and len(new_messages) > 0:
                last_msg = new_messages[-1]
                if 'content' in last_msg:
                    # Truncate last message to fit within limit
                    available_tokens = max_context_tokens - estimate_messages_tokens(new_messages[:-1])
                    max_chars = available_tokens * 4  # Rough conversion
                    if len(last_msg['content']) > max_chars:
                        last_msg['content'] = last_msg['content'][:max_chars] + "... [truncated]"
                        logger.warning(f"Truncated last message to fit within token limit")
        
        return new_messages
    else:
        # If summarization failed, apply aggressive compression
        logger.warning("Summarization failed, applying aggressive compression...")
        compressed_messages = []
        
        # Keep system message
        if messages[0].get('role') == 'system':
            compressed_messages.append(messages[0])
        
        # Keep only the last 1-2 messages (most recent)
        # Try to keep 2 messages first
        if len(messages) > 1:
            compressed_messages.extend(messages[-2:])
        else:
            compressed_messages.extend(messages)
        
        compressed_estimated = estimate_messages_tokens(compressed_messages)
        
        # If still exceeds, keep only last 1 message
        if compressed_estimated > max_context_tokens and len(compressed_messages) > 1:
            logger.warning(f"Still exceeds after keeping 2 messages ({compressed_estimated} tokens), keeping only last message")
            compressed_messages = [compressed_messages[0], compressed_messages[-1]]
            compressed_estimated = estimate_messages_tokens(compressed_messages)
        
        # If still exceeds, truncate the last message
        if compressed_estimated > max_context_tokens and len(compressed_messages) > 0:
            last_msg = compressed_messages[-1]
            if 'content' in last_msg:
                available_tokens = max_context_tokens - estimate_messages_tokens(compressed_messages[:-1])
                max_chars = max(100, available_tokens * 4)  # At least 100 chars
                if len(last_msg['content']) > max_chars:
                    last_msg['content'] = last_msg['content'][:max_chars] + "... [truncated]"
                    logger.warning(f"Truncated last message to {max_chars} chars to fit within token limit")
        
        final_estimated = estimate_messages_tokens(compressed_messages)
        logger.info(f"After aggressive compression: {final_estimated} tokens (reduced from {estimated_tokens})")
        
        return compressed_messages


def handle_api_response(response, turn: int, max_turns: int, messages: List[Dict]) -> Optional[str]:
    """
    Handle API response and extract assistant message.
    
    Args:
        response: API response object
        turn: Current turn number
        max_turns: Maximum number of turns
        messages: Conversation messages list
    
    Returns:
        Assistant message content, or None if invalid
    """
    # Log response metadata for debugging (INFO when length/empty to diagnose truncation)
    usage = getattr(response, 'usage', None) if response else None
    if usage:
        pt, ct = getattr(usage, 'prompt_tokens', None), getattr(usage, 'completion_tokens', None)
        tot = getattr(usage, 'total_tokens', None)
        logger.debug(f"Turn {turn + 1}: API usage - prompt_tokens={pt}, completion_tokens={ct}, total_tokens={tot}")
    
    # Check if response is valid
    if not response or not response.choices or len(response.choices) == 0:
        logger.error(f"Turn {turn + 1}: Empty or invalid response from API (no choices)")
        if turn < max_turns - 1:
            messages.append({
                "role": "user",
                "content": "ERROR: The system received an empty response. Please provide your analysis or predictions. If providing predictions, use the exact JSON format specified."
            })
        return None
    
    choice = response.choices[0]
    finish_reason = getattr(choice, 'finish_reason', None)
    
    # Log finish_reason for debugging
    if finish_reason:
        logger.info(f"Turn {turn + 1}: Finish reason: {finish_reason}")
        if finish_reason == 'length':
            logger.warning(f"Turn {turn + 1}: Response was truncated due to length limit. "
                         f"This may indicate max_tokens is too small or prompt is too long.")
        elif finish_reason == 'content_filter':
            logger.warning(f"Turn {turn + 1}: Response was filtered by content filter.")
        elif finish_reason == 'stop':
            logger.debug(f"Turn {turn + 1}: Response completed normally.")
    
    assistant_message_raw = choice.message.content
    if assistant_message_raw is None:
        logger.error(f"Turn {turn + 1}: Response content is None (finish_reason: {finish_reason})")
        if turn < max_turns - 1:
            messages.append({
                "role": "user",
                "content": "ERROR: The system received an empty response. Please provide your analysis or predictions. If providing predictions, use the exact JSON format specified."
            })
        return None
    
    assistant_message = assistant_message_raw.strip()
    
    # Check if response is empty
    if not assistant_message or len(assistant_message) == 0:
        logger.warning(f"Turn {turn + 1}: Response is empty (length: 0, finish_reason: {finish_reason})")
        if finish_reason == 'length':
            usage = getattr(response, 'usage', None) if response else None
            pt = getattr(usage, 'prompt_tokens', None) if usage else None
            logger.error(
                f"Turn {turn + 1}: CRITICAL - Response was truncated to empty (finish_reason=length). "
                f"Prompt used too much of the context window, leaving no room for the model to generate. "
                f"Actual prompt_tokens from API: {pt}. "
                f"Fix: reduce prompt size (fewer years/data) or increase config max_tokens."
            )
        if turn < max_turns - 1:
            messages.append({
                "role": "user",
                "content": "ERROR: Your response was empty. Please provide your analysis, questions, or predictions. If providing predictions, use the exact JSON format specified."
            })
        return None
    
    return assistant_message
