"
I test how `AIGeneratedText` turns bytes, cut at any place, into text.
"
Class {
	#name : 'AIGeneratedTextTest',
	#superclass : 'TestCase',
	#category : 'AI-PharoInfer-Tests-Tests',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Tests'
}

{ #category : 'private' }
AIGeneratedTextTest >> piecesOf: aByteArray by: aSize stoppingAt: stops [

	| pieces text |
	pieces := OrderedCollection new.
	text := AIGeneratedText stoppingAt: stops onText: [ :piece | pieces add: piece ].
	1 to: aByteArray size by: aSize do: [ :start |
		text addBytes: (aByteArray copyFrom: start to: (start + aSize - 1 min: aByteArray size)) ].
	text flush.
	^ pieces
]

{ #category : 'tests' }
AIGeneratedTextTest >> testEarliestStopSequenceWins [

	#( 1 3 50 ) do: [ :size |
		self
			assert: ('' join: (self piecesOf: 'one two three' asByteArray by: size stoppingAt: #( 'three' 'two' '' )))
			equals: 'one ' ]
]

{ #category : 'tests' }
AIGeneratedTextTest >> testInvalidBytesDoNotLoseTheRest [

	| text |
	text := '' join: (self piecesOf: #[ 97 16rFF 98 16rE6 16rBC ] by: 1 stoppingAt: #(  )).
	self assert: (text includes: $a).
	self assert: (text includes: $b)
]

{ #category : 'tests' }
AIGeneratedTextTest >> testStartOfAStopSequenceIsKeptWhenTheRestNeverComes [

	self
		assert: ('' join: (self piecesOf: 'a <en <end' asByteArray by: 1 stoppingAt: #( '<end>' )))
		equals: 'a <en <end'
]

{ #category : 'tests' }
AIGeneratedTextTest >> testTextDoesNotDependOnWhereItIsCut [

	| text |
	text := String withAll: { $a. (Character value: 233). (Character value: 16r6F22). (Character value: 16r1F980). $z }.
	1 to: 12 do: [ :size |
		| pieces |
		pieces := self piecesOf: text utf8Encoded by: size stoppingAt: #( 'stop' ).
		self assert: ('' join: pieces) equals: text ]
]

{ #category : 'tests' }
AIGeneratedTextTest >> testTextIsNotHeldBackWithoutReason [

	self
		assert: (self piecesOf: 'abc' asByteArray by: 1 stoppingAt: #( 'xyz' )) asArray
		equals: #( 'a' 'b' 'c' )
]
