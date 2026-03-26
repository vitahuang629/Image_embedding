import requests
url = "http://127.0.0.1:5000/api/search"
payload = {"query": "sis"} # 把這裡換成您想搜尋的字
headers = {"Content-Type": "application/json"}
response = requests.post(url, json=payload, headers=headers)
print(response.json())