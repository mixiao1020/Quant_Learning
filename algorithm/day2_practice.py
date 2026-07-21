data_list = [2,4,6,8,10]
for i in range(len(data_list)):
    print(data_list[i]*2)
    print(i)

data_dict = {"name":"mhs","age":18,"major":"ms"}
print(f"my major is {data_dict['major']}")

list_a = [1,2,3,4,5]
list_b = [4,5,6,7,8]
print(set(list_a) & set(list_b))