-- One atomic transition of a provider/model request gate. All times use Redis.
local state, active, retries = KEYS[1], KEYS[2], KEYS[3]
local action, token = ARGV[1], ARGV[2]
local ceiling, spacing, lease = tonumber(ARGV[3]), tonumber(ARGV[4]), tonumber(ARGV[5])
local epoch, retry_after, jitter = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8])
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local retention = math.ceil(math.max(3600, lease + 900))
redis.call('ZREMRANGEBYSCORE', active, '-inf', now)
redis.call('ZREMRANGEBYSCORE', retries, '-inf', now)

if action == 'abandon' then
    redis.call('ZREM', active, token)
    redis.call('ZREM', retries, token)
    return '{}'
end

if redis.call('EXISTS', state) == 0 then
    redis.call('HSET', state, 'mode', 'normal', 'epoch', 0, 'cap', ceiling,
               'target', ceiling, 'strikes', 0, 'next_start', 0, 'next_ramp', 0)
end
local mode = redis.call('HGET', state, 'mode')
local current_epoch = tonumber(redis.call('HGET', state, 'epoch'))
local cap = tonumber(redis.call('HGET', state, 'cap'))
local target = math.max(ceiling, tonumber(redis.call('HGET', state, 'target')))
local next_start = tonumber(redis.call('HGET', state, 'next_start'))
local next_ramp = tonumber(redis.call('HGET', state, 'next_ramp'))
local acquired = false
-- Waiting schedulers poll at least every five seconds. Their retry priority
-- must expire promptly if the worker dies during cooldown.
if redis.call('ZSCORE', retries, token) then
    redis.call('ZADD', retries, now + 30, token)
end

if action == 'throttled' then
    redis.call('ZREM', active, token)
    redis.call('ZADD', retries, now + 30, token)
    -- Multiple failures from the same old burst count as one congestion event.
    if epoch == current_epoch then
        current_epoch = current_epoch + 1
        local strikes = tonumber(redis.call('HGET', state, 'strikes')) + 1
        local delay = 60
        if strikes == 1 then delay = 3 elseif strikes == 2 then delay = 10 end
        next_start = math.max(now + delay * jitter, now + retry_after)
        cap, mode, next_ramp = 1, 'throttled', 0
        redis.call('HSET', state, 'strikes', strikes)
    else
        -- Late failures cannot shorten a newer cooldown or reset its epoch.
        next_start = math.max(next_start, now + retry_after)
    end
elseif action == 'success' or action == 'error' then
    local owned = redis.call('ZREM', active, token)
    if action == 'success' then
        redis.call('ZREM', retries, token)
        if owned == 1 and epoch == current_epoch and mode == 'throttled' then
            mode = 'recovering'
            next_ramp, next_start = now + 60, now + 60
        end
    end
elseif action == 'acquire' then
    if mode == 'recovering' and now >= next_ramp then
        -- Never jump multiple slots after an idle interval.
        cap = math.min(target, cap + 1)
        next_ramp = now + 60
        if cap >= target then
            mode = 'normal'
            redis.call('HSET', state, 'strikes', 0)
        end
    end
    local effective = ceiling
    if mode ~= 'normal' then effective = math.min(ceiling, cap) end
    local retry_priority = redis.call('ZCARD', retries) == 0 or redis.call('ZSCORE', retries, token)
    if redis.call('ZCARD', active) < effective and now >= next_start and retry_priority then
        acquired = true
        redis.call('ZADD', active, now + lease, token)
        if redis.call('ZSCORE', retries, token) then
            redis.call('ZADD', retries, now + lease, token)
        end
        local interval = spacing
        if mode == 'recovering' then interval = math.max(interval, 60) end
        next_start = now + interval
    end
else
    return redis.error_reply('Unknown request admission action')
end

redis.call('HSET', state, 'mode', mode, 'epoch', current_epoch, 'cap', cap,
           'target', target, 'next_start', next_start, 'next_ramp', next_ramp)
for _, key in ipairs(KEYS) do redis.call('EXPIRE', key, retention) end
local effective = ceiling
if mode ~= 'normal' then effective = math.min(ceiling, cap) end
local wait = math.max(0, next_start - now)
local retry_in = cjson.null
if mode ~= 'normal' and not acquired and wait > 0 then retry_in = math.ceil(wait) end
return cjson.encode({acquired=acquired, epoch=current_epoch, wait_seconds=math.max(0.25, wait),
    status={mode=mode, concurrency=effective, limit=ceiling, retry_after_seconds=retry_in}})
