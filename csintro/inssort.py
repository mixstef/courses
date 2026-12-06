
def insertion_sort(l):
	
	# for all items except 1st, beginning -> end
	for i in range(1,len(l)):

		j = i		
		# move selected item to correct position, towards beginning
		while j>0 and l[j-1]>l[j]:
			
			l[j-1],l[j] = l[j],l[j-1]	# swap l[j] and l[j-1]
			j -= 1
		
		
# test list
l = [10,3,-7,12,-11,5,10,23,1]
print('initial:',l)
insertion_sort(l)
print('sorted:',l)
