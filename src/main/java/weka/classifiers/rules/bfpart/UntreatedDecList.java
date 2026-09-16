package weka.classifiers.rules.bfpart;

import weka.core.Instances;
import weka.core.Utils;

public class UntreatedDecList{
	private C45PruneableBFDecList parent = null, node = null;
	private int sonNumber;
	private double choiceCriteriaValue;
	private Instances data = null;
	
	public UntreatedDecList() {
		super();
		// TODO Auto-generated constructor stub
	}

	

	public UntreatedDecList(C45PruneableBFDecList parent,
			C45PruneableBFDecList node, int sonNumber, double choiceCriteriaValue,
			Instances data) {
		super();
		this.parent = parent;
		this.node = node;
		this.sonNumber = sonNumber;
		this.choiceCriteriaValue = choiceCriteriaValue;
		this.data = data;
	}



	public int getSonNumber() {
		return sonNumber;
	}



	public void setSonNumber(int sonNumber) {
		this.sonNumber = sonNumber;
	}



	public C45PruneableBFDecList getParent() {
		return parent;
	}

	public void setParent(C45PruneableBFDecList parent) {
		this.parent = parent;
	}

	public C45PruneableBFDecList getNode() {
		return node;
	}

	public void setNode(C45PruneableBFDecList node) {
		this.node = node;
	}

	


	public double getChoiceCriteriaValue() {
		return choiceCriteriaValue;
	}



	public void setChoiceCriteriaValue(double choiceCriteriaValue) {
		this.choiceCriteriaValue = choiceCriteriaValue;
	}



	public Instances getData() {
		return data;
	}

	public void setData(Instances data) {
		this.data = data;
	}

	

	@Override
	public String toString() {
		if(parent == null)
		return "UntreatedDecList [parent=" + parent + ", node=" + node.getNodeIndex()
				+ ", sonNumber=" + sonNumber + ", choiceCriteriaValue=" + choiceCriteriaValue + "]";
		else
			return "UntreatedDecList [parent=" + parent.getNodeIndex() + ", node=" + node.getNodeIndex()
					+ ", sonNumber=" + sonNumber + ", choiceCriteriaValue=" + choiceCriteriaValue + "]";
	}	
}
