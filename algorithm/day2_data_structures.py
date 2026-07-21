prices = [10.5,11.2,10.8,11.5]

print(prices[0])
print(prices[-1])

prices.append(12.0)
print(prices)

prices.remove(10.8)
print(prices)

prices[1] = 9.9
print(prices)

last_three = prices[-3:-1]
print(last_three)

stock_info = {
    "code":"000001",
    "name":"平安银行",
    "close":11.5,
    "volume":1000000
}

print(stock_info["name"])
print(stock_info.get("close"))

stock_info["high"] = 12.0
stock_info["close"] = 10.5
print(stock_info)

for key,value in stock_info.items():
    print(f"键:{key} -> 值:{value}")

trade_list = ["000001","000002","000001","000003","000002"]
unique_codes = set(trade_list)
print(unique_codes)

# 1. 增
unique_codes.add("000004")
print(unique_codes)

# 2. 删
unique_codes.remove("000001")
print(unique_codes)

# 3. 集合运算（超级实用！）
set_a = {"茅台", "五粮液", "泸州老窖"}
set_b = {"五粮液", "洋河", "汾酒"}

# 交集（两个集合都有的）
print(set_a & set_b)   # 输出 {'五粮液'}

# 并集（合在一起）
print(set_a | set_b)   # 输出 {'茅台', '五粮液', '泸州老窖', '洋河', '汾酒'}

# 差集（我有但你没有的）
print(set_a - set_b)   # 输出 {'茅台', '泸州老窖'}