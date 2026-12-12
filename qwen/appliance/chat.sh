#!/bin/busybox sh
url="http://127.0.0.1:$1"
echo "Loading Qwen4..."
until /bin/busybox wget -q -O /dev/null "$url/health"; do
    kill -0 "$2" 2>/dev/null || { echo "Engine exited during startup."; exec /bin/busybox sh; }
    sleep 1
done
echo "Qwen4 is ready. /reset clears the conversation. /off powers down."
history='[]'
while printf '\nYou> ' && IFS= read -r prompt; do
    case "$prompt" in
        /off) exec /bin/busybox poweroff -f ;;
        /reset) history='[]'; continue ;;
        '') continue ;;
    esac
    request=$(printf %s "$history" | jq -c --arg p "$prompt" '{messages:(. + [{role:"user",content:$p}]),stream:false,reasoning_effort:"off"}') || continue
    printf %s "$request" > /tmp/chat-request
    if /bin/busybox wget -O /tmp/chat-response -q --header 'Content-Type: application/json' --post-file /tmp/chat-request "$url/v1/chat/completions" &&
        jq -er '.choices[0].message.content | strings' /tmp/chat-response; then
        history=$(jq -c --slurpfile reply /tmp/chat-response '.messages + [$reply[0].choices[0].message | {role,content}]' /tmp/chat-request)
    else
        echo "Request failed. Use /reset if the context is full."
    fi
done
exec /bin/busybox poweroff -f
