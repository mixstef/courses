
def binsearch(l,i):

	""" search list l for number i,
	return position if found, None otherwise """
	
	# initial search limits
	start = 0	
	end = len(l)-1
	
	while end>=start:
		
		mid = (start+end)//2	# middle position in list
		
		if i==l[mid]: return mid
		
		if i<l[mid]:
			end = mid-1	# use lower half
		else:
			start = mid+1	# i>l[mid], use upper half
		
	# if here, i not found - return None
	

# example sorted list
l = [-11,-7,1,3,5,10,10,12,23]

# search for numbers
print(binsearch(l,1))	# will print 2
print(binsearch(l,11))	# will print None (not found)

