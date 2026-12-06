
def quick_sort(l):
	
	if len(l)<=1:	# end of recursion
		return l
	
	# split list to lower/higher than 1st element parts	
	low,p,high = partition(l)	# low and high are lists
	
	# recurse into sublists then combine results
	newlist = quick_sort(low)+[p]+quick_sort(high)

	return newlist

	
def partition(l):

	""" utility function to split list l into
	lower/higher than 1st element parts """
	
	p,rest = l[0],l[1:]
	low = [x for x in rest if x<=p]
	high = [x for x in rest if x>p]

	return low,p,high
	
			
# test list
l = [2,3,-7,12,-11]
print('initial:',l)
nl = quick_sort(l)
print('sorted:',nl)
